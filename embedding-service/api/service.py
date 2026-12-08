"""Hàm dùng riêng cho API search: giải mã base64, gọi dữ liệu DB, so sánh độ khớp."""
import base64

from shared import db, embedding

SIMILARITY_THRESHOLD = 0.90


def decode_base64_image(img_b64: str) -> bytes:
    """Giải mã chuỗi base64 (hỗ trợ cả dạng data:image/...;base64,...) thành bytes."""
    raw = img_b64.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    return base64.b64decode(raw, validate=True)


def fetch_product_embeddings():
    """Hàm chuyên gọi dữ liệu embedding từ bảng products."""
    with db.connect() as conn:
        return db.get_all_vectors(conn)


def compare_embeddings(query_vec: list[float], rows, threshold: float = SIMILARITY_THRESHOLD) -> list[int]:
    """Hàm chuyên so sánh vector ảnh truy vấn với dữ liệu DB, trả về list id có độ khớp > threshold."""
    matched: list[tuple[int, float]] = []
    for pid, vec in rows:
        score = embedding.cosine(query_vec, vec)
        if score > threshold:
            matched.append((pid, score))
    matched.sort(key=lambda item: item[1], reverse=True)
    return [pid for pid, _ in matched]
