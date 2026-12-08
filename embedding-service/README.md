# Tìm sản phẩm bằng ảnh & Tự động điền `products.for_ai.item.auto`

## Cấu trúc thư mục
```
embedding-service/
├── shared/               # Hàm dùng chung
│   ├── embedding.py      # CLIP model: tải ảnh, embed_bytes, embed_url, cosine
│   └── db.py             # Kết nối PostgreSQL, trigger, query products.for_ai
├── worker/               # Service chạy nền
│   ├── classifier.py     # Hàm riêng: phân loại category, sub_category, primary_color
│   └── main.py           # Entrypoint chạy nền (LISTEN product_changed + polling)
├── api/                  # API tìm kiếm ảnh
│   ├── service.py        # Hàm riêng: decode base64, gọi DB, so sánh > 90%
│   └── main.py           # FastAPI app: POST /search-img
└── requirements.txt
```

## Cấu trúc `products.for_ai`
```json
{
  "item": {
    "auto": {
      "embedding": [0.01, ...],
      "category": "Áo khoác",
      "sub_category": "Hoodie",
      "primary_color": "Đen"
    },
    "manual": {
      "gender": "Unisex",
      "style": "Streetwear"
    }
  }
}
```
- `worker` đọc ảnh từ `products.image`, chỉ cập nhật `for_ai.item.auto` khi rỗng/thiếu hoặc khi `products.image` thay đổi, **giữ nguyên hoàn toàn** `for_ai.item.manual`.

## Cài đặt (1 lần)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Chạy (trong thư mục `embedding-service`, đã `source .venv/bin/activate`)
```bash
python -m worker.main                           # terminal 1: chạy nền
uvicorn api.main:app --host 0.0.0.0 --port 8082 # terminal 2: API search
```

## Gọi API `POST /search-img`
```bash
curl -X POST http://localhost:8082/search-img \
  -H "Content-Type: application/json" \
  -d '{"img": "<base64_image>"}'
# {"ids": [4, 7]}
```
Trang test trên trình duyệt: http://localhost:8082/docs

DB mặc định: `postgresql://postgres:123456@localhost:5432/mobile_ck` (đổi bằng biến `DATABASE_URL`).
Muốn xử lý lại các product bị lỗi tải ảnh:
```sql
UPDATE products
SET for_ai = for_ai #- '{item,auto,error}'
WHERE for_ai->'item'->'auto'->>'error' IS NOT NULL;
```
