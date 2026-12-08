"""Entrypoint FastAPI cho endpoint POST /search-img.

Chạy từ thư mục embedding-service:
    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from api import service
from shared import embedding

app = FastAPI()


class SearchImgRequest(BaseModel):
    img: str


@app.post("/search-img")
def search_img(payload: SearchImgRequest):
    try:
        img_bytes = service.decode_base64_image(payload.img)
        query_vec = embedding.embed_bytes(img_bytes)
    except Exception:
        raise HTTPException(400, "Chuỗi base64 hoặc ảnh không hợp lệ")

    rows = service.fetch_product_embeddings()
    ids = service.compare_embeddings(query_vec, rows, threshold=service.SIMILARITY_THRESHOLD)
    return {"ids": ids}
