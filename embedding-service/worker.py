"""Entrypoint: setup schema → LISTEN → quét bù → xử lý thông báo + quét định kỳ."""
import logging
import signal
import sys
import time

import psycopg

import config
import db
from model import ClipEmbedder

logging.basicConfig(
    level=config.LOG_LEVEL,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("worker")

_stop = False


def _handle_signal(signum, _frame):
    global _stop
    log.info("Nhận tín hiệu %s, đang dừng...", signal.Signals(signum).name)
    _stop = True


def process_product(conn, embedder: ClipEmbedder, product_id: str) -> None:
    row = db.get_pending_product(conn, product_id)
    if row is None:
        log.debug("Bỏ qua id=%s (không tồn tại hoặc không ở trạng thái pending)", product_id)
        return
    pid, image_url = row
    t0 = time.perf_counter()
    try:
        vec = embedder.embed_url(image_url)
    except psycopg.Error:
        raise
    except Exception as e:  # ảnh hỏng, tải lỗi, file không tồn tại...
        log.error("FAILED id=%s url=%s: %s: %s", pid, image_url, type(e).__name__, e)
        db.mark_failed(conn, pid, image_url)
        return
    elapsed = time.perf_counter() - t0
    if db.save_embedding(conn, pid, image_url, vec):
        log.info("DONE id=%s (%.2fs)", pid, elapsed)
    else:
        log.info("id=%s đã thay đổi trong lúc xử lý, bỏ kết quả (sẽ xử lý lại)", pid)


def scan_pending(conn, embedder: ClipEmbedder, reason: str) -> None:
    ids = db.fetch_pending_ids(conn)
    if ids:
        log.info("Quét bù (%s): %d sản phẩm pending", reason, len(ids))
    for pid in ids:
        if _stop:
            break
        process_product(conn, embedder, pid)


def run_session(embedder: ClipEmbedder) -> None:
    """Một phiên làm việc với DB; ném lỗi psycopg ra ngoài để reconnect."""
    db.setup_schema()
    with db.connect(autocommit=True) as listen_conn, db.connect_with_vector() as work_conn:
        # LISTEN trước khi quét để không lỡ thông báo đến trong lúc quét.
        listen_conn.execute(f"LISTEN {config.NOTIFY_CHANNEL}")
        log.info("Đang LISTEN kênh '%s'", config.NOTIFY_CHANNEL)

        scan_pending(work_conn, embedder, "khởi động")
        last_scan = time.monotonic()

        while not _stop:
            for notify in listen_conn.notifies(timeout=1.0):
                if _stop:
                    break
                process_product(work_conn, embedder, notify.payload)
            if not _stop and time.monotonic() - last_scan >= config.RESCAN_INTERVAL:
                scan_pending(work_conn, embedder, "định kỳ")
                last_scan = time.monotonic()


def main() -> int:
    if not config.DATABASE_URL:
        log.error("Thiếu biến môi trường DATABASE_URL")
        return 1
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    log.info("Khởi động embedding worker (model=%s/%s, rescan=%ss)",
             config.MODEL_NAME, config.MODEL_PRETRAINED, config.RESCAN_INTERVAL)
    embedder = ClipEmbedder()

    backoff = 1
    while not _stop:
        try:
            run_session(embedder)
            backoff = 1
        except psycopg.OperationalError as e:
            log.error("Mất kết nối DB: %s. Thử lại sau %ss", e, backoff)
        except psycopg.Error as e:
            log.exception("Lỗi DB: %s. Thử lại sau %ss", e, backoff)
        else:
            continue
        # chờ có thể ngắt bằng tín hiệu
        deadline = time.monotonic() + backoff
        while not _stop and time.monotonic() < deadline:
            time.sleep(0.2)
        backoff = min(backoff * 2, 30)

    log.info("Worker đã dừng")
    return 0


if __name__ == "__main__":
    sys.exit(main())
