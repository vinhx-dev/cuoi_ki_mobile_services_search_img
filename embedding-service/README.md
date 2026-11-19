# embedding-service

Background worker tạo embedding CLIP (ViT-B-32/openai, 512 chiều, L2-normalized) cho ảnh sản phẩm
và lưu vào cột `products.embedding` (pgvector). Chạy độc lập với BE: BE chỉ INSERT/UPDATE
`products`, trigger trong DB gửi `pg_notify('new_product', id)` và worker xử lý ngầm.

## Luồng
1. Khởi động: load model 1 lần (giữ trong RAM) → setup schema idempotent
   (extension `vector`, cột `embedding`, `embedding_status`, function + trigger).
2. `LISTEN new_product` (connection autocommit riêng) → quét bù mọi sản phẩm `pending`.
3. Nhận id từ NOTIFY → xử lý nếu còn `pending`; mỗi `RESCAN_INTERVAL` giây quét bù lại.
4. Thành công → `done`; lỗi tải/ảnh hỏng → `failed` (có log), worker không crash.
5. Mất kết nối DB → tự kết nối lại (backoff 1→30s). SIGINT/SIGTERM → dừng gọn.

Khi `image_url` thay đổi, trigger BEFORE UPDATE reset `embedding = NULL, embedding_status = 'pending'`,
trigger AFTER UPDATE gửi NOTIFY → worker tạo lại embedding.

`image_url` hỗ trợ: `http(s)://...`, `file:///...`, hoặc đường dẫn file local.

## Biến môi trường
| Biến | Mặc định |
|---|---|
| `DATABASE_URL` | (bắt buộc) |
| `MODEL_NAME` | `ViT-B-32` |
| `MODEL_PRETRAINED` | `openai` |
| `RESCAN_INTERVAL` | `60` |
| `DOWNLOAD_TIMEOUT` | `10` |
| `LOG_LEVEL` | `INFO` |

## Chạy local (Python 3.11)
```bash
cd embedding-service
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/app
python worker.py
```
Postgres phải có extension pgvector (vd image `pgvector/pgvector:pg16`) và user có quyền
`CREATE EXTENSION`, `ALTER TABLE products`, tạo trigger.

## Chạy Docker
```bash
docker compose up -d --build        # db (pgvector) + embedding-worker
docker compose logs -f embedding-worker
```

## Kiểm thử
```bash
psql postgresql://postgres:postgres@localhost:5432/app
```
```sql
-- 1. ảnh hợp lệ
INSERT INTO products (name, image_url)
VALUES ('cat', 'https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg') RETURNING id;
-- vài giây sau:
SELECT id, embedding_status, vector_dims(embedding) FROM products ORDER BY id DESC LIMIT 1;
-- kỳ vọng: done | 512

-- 2. ảnh hỏng
INSERT INTO products (name, image_url) VALUES ('broken', 'https://example.com/khong-ton-tai.jpg');
SELECT id, embedding_status FROM products ORDER BY id DESC LIMIT 1;   -- kỳ vọng: failed
-- worker vẫn chạy (xem log), insert tiếp ảnh hợp lệ vẫn ra 'done'.

-- Thử lại các sản phẩm failed:
UPDATE products SET embedding_status = 'pending' WHERE embedding_status = 'failed';
```

Tìm sản phẩm tương tự (cosine distance `<=>`):
```bash
python search_example.py 1        # 10 sản phẩm giống id=1 nhất
```
Khi dữ liệu lớn, nên tạo index:
`CREATE INDEX ON products USING hnsw (embedding vector_cosine_ops);`
