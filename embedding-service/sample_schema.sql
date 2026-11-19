-- Schema GIẢ ĐỊNH chỉ dùng cho docker-compose mẫu (dự án chưa có bảng products thật).
CREATE TABLE IF NOT EXISTS products (
    id         BIGSERIAL PRIMARY KEY,
    name       TEXT NOT NULL,
    image_url  TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
