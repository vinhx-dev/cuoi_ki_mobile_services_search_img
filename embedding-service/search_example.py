"""Tìm 10 sản phẩm tương tự một sản phẩm theo id.

Cách dùng: python search_example.py <product_id> [limit]
"""
import sys

import config
import db


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    if not config.DATABASE_URL:
        print("Thiếu DATABASE_URL")
        return 1
    product_id = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    db.setup_schema()  # để biết kiểu cột id
    with db.connect_with_vector() as conn:
        rows = db.find_similar(conn, product_id, limit)
    if not rows:
        print(f"Không có kết quả (sản phẩm {product_id} chưa có embedding hoặc không tồn tại)")
        return 0
    print(f"Sản phẩm tương tự id={product_id}:")
    for pid, name, url, dist in rows:
        print(f"  id={pid:<8} distance={dist:.4f} similarity={1 - dist:.4f}  {name}  {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
