"""Entrypoint chạy nền: tự động điền products.for_ai.item.auto cho product mới / đổi ảnh.

Chạy từ thư mục embedding-service:
    python -m worker.main   (Ctrl+C để dừng)
"""
import time

from shared import db
from worker import classifier


def process_all(conn):
    for product_id, image_url in db.get_unprocessed(conn):
        if not image_url:
            db.save_error(conn, product_id, "product chưa có ảnh")
            print(f"FAILED product {product_id}: chưa có ảnh")
            continue
        try:
            auto_data = classifier.analyze_url(image_url)
            db.save_auto(conn, product_id, auto_data)
            print(
                f"DONE   product {product_id}: "
                f"{auto_data['category']} / {auto_data['sub_category']} / {auto_data['primary_color']}"
            )
        except Exception as e:
            db.save_error(conn, product_id, str(e))
            print(f"FAILED product {product_id}: {e}")


def main():
    while True:
        try:
            with db.connect() as conn:
                db.setup_triggers(conn)
                conn.execute("LISTEN product_changed")
                print("Worker đang chạy, chờ product mới...")
                process_all(conn)
                while True:
                    for _ in conn.notifies(timeout=30, stop_after=1):
                        pass
                    process_all(conn)
        except KeyboardInterrupt:
            print("Đã dừng")
            return
        except Exception as e:
            print(f"Lỗi DB: {e} -> thử lại sau 5s")
            time.sleep(5)


if __name__ == "__main__":
    main()
