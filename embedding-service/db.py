"""Kết nối PostgreSQL, setup schema/trigger và các query."""
import logging

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

import config

log = logging.getLogger(__name__)

# Kiểu dữ liệu thực tế của products.id (int, bigint, uuid...) — phát hiện lúc setup
# để có thể CAST id nhận từ NOTIFY (dạng text) về đúng kiểu, giữ được index.
_ID_TYPE = "text"


def connect(autocommit: bool = False) -> psycopg.Connection:
    conn = psycopg.connect(config.DATABASE_URL, autocommit=autocommit)
    return conn


def connect_with_vector() -> psycopg.Connection:
    conn = connect(autocommit=True)
    register_vector(conn)
    return conn


SETUP_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

ALTER TABLE products ADD COLUMN IF NOT EXISTS embedding vector({config.EMBEDDING_DIM});
ALTER TABLE products ADD COLUMN IF NOT EXISTS embedding_status varchar(20) DEFAULT 'pending';

CREATE OR REPLACE FUNCTION notify_new_product() RETURNS trigger AS $$
BEGIN
    PERFORM pg_notify('{config.NOTIFY_CHANNEL}', NEW.id::text);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Khi đổi ảnh: reset embedding về pending để worker xử lý lại
-- (cần thiết vì worker chỉ xử lý sản phẩm 'pending').
CREATE OR REPLACE FUNCTION reset_product_embedding() RETURNS trigger AS $$
BEGIN
    NEW.embedding := NULL;
    NEW.embedding_status := 'pending';
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS products_reset_embedding ON products;
CREATE TRIGGER products_reset_embedding
    BEFORE UPDATE OF image_url ON products
    FOR EACH ROW
    WHEN (OLD.image_url IS DISTINCT FROM NEW.image_url)
    EXECUTE FUNCTION reset_product_embedding();

DROP TRIGGER IF EXISTS products_notify_insert ON products;
CREATE TRIGGER products_notify_insert
    AFTER INSERT ON products
    FOR EACH ROW
    EXECUTE FUNCTION notify_new_product();

DROP TRIGGER IF EXISTS products_notify_image_update ON products;
CREATE TRIGGER products_notify_image_update
    AFTER UPDATE OF image_url ON products
    FOR EACH ROW
    WHEN (OLD.image_url IS DISTINCT FROM NEW.image_url)
    EXECUTE FUNCTION notify_new_product();

-- Xử lý bù cho dữ liệu cũ chưa có trạng thái (không reset các bản ghi 'failed').
UPDATE products SET embedding_status = 'pending'
 WHERE embedding IS NULL AND embedding_status IS NULL;
"""


def setup_schema() -> None:
    """Idempotent: chạy nhiều lần không lỗi."""
    global _ID_TYPE
    with connect(autocommit=False) as conn:
        with conn.cursor() as cur:
            # Khoá để nhiều worker khởi động cùng lúc không đụng nhau khi tạo trigger.
            cur.execute("SELECT pg_advisory_xact_lock(hashtext('embedding_service_setup'))")
            cur.execute(SETUP_SQL)
            cur.execute(
                """SELECT format_type(a.atttypid, a.atttypmod)
                     FROM pg_attribute a
                    WHERE a.attrelid = 'products'::regclass AND a.attname = 'id'"""
            )
            row = cur.fetchone()
        conn.commit()
    if not row:
        raise RuntimeError("Bảng products không có cột id")
    _ID_TYPE = row[0]
    log.info("Setup schema xong (products.id kiểu %s)", _ID_TYPE)


def fetch_pending_ids(conn: psycopg.Connection) -> list[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT id::text FROM products WHERE embedding_status = 'pending' ORDER BY id")
        return [r[0] for r in cur.fetchall()]


def get_pending_product(conn: psycopg.Connection, product_id: str):
    """Trả về (id, image_url) nếu sản phẩm đang 'pending', ngược lại None."""
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT id::text, image_url FROM products "
            f"WHERE id = %s::text::{_ID_TYPE} AND embedding_status = 'pending'",
            (product_id,),
        )
        return cur.fetchone()


def save_embedding(conn, product_id: str, image_url: str, vec: np.ndarray) -> bool:
    """Chỉ ghi nếu image_url chưa bị đổi trong lúc đang embed."""
    with conn.cursor() as cur:
        cur.execute(
            f"UPDATE products SET embedding = %s, embedding_status = 'done' "
            f"WHERE id = %s::text::{_ID_TYPE} AND embedding_status = 'pending' "
            f"AND image_url IS NOT DISTINCT FROM %s",
            (vec, product_id, image_url),
        )
        return cur.rowcount > 0


def mark_failed(conn, product_id: str, image_url: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            f"UPDATE products SET embedding_status = 'failed' "
            f"WHERE id = %s::text::{_ID_TYPE} AND embedding_status = 'pending' "
            f"AND image_url IS NOT DISTINCT FROM %s",
            (product_id, image_url),
        )


def find_similar(conn, product_id: str, limit: int = 10):
    """10 sản phẩm gần nhất theo cosine distance (<=>)."""
    with conn.cursor() as cur:
        cur.execute(
            f"""SELECT p.id, p.name, p.image_url, p.embedding <=> t.embedding AS distance
                  FROM products p,
                       (SELECT id, embedding FROM products WHERE id = %s::text::{_ID_TYPE}) t
                 WHERE p.id <> t.id AND p.embedding IS NOT NULL AND t.embedding IS NOT NULL
                 ORDER BY p.embedding <=> t.embedding
                 LIMIT %s""",
            (product_id, limit),
        )
        return cur.fetchall()
