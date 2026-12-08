"""Hàm dùng chung cho model CLIP: tải ảnh, tạo vector embedding 512 số và tính cosine."""
import io

import numpy as np
import open_clip
import requests
import torch
from PIL import Image

print("Đang load model CLIP (lần đầu sẽ tải ~350MB)...")
_model, _, _preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai", force_quick_gelu=True
)
_model.eval()
_tokenizer = open_clip.get_tokenizer("ViT-B-32")
print("Load model xong")


def fetch_image_bytes(url: str) -> bytes:
    """Tải bytes ảnh từ URL."""
    resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    return resp.content


@torch.no_grad()
def encode_image_tensor(data: bytes) -> torch.Tensor:
    """Bytes ảnh -> tensor vector 512 chiều đã chuẩn hoá độ dài = 1."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    vec = _model.encode_image(_preprocess(img).unsqueeze(0))[0]
    return vec / vec.norm()


@torch.no_grad()
def encode_text(texts: list[str]) -> torch.Tensor:
    """Danh sách mô tả text -> tensor vector đã chuẩn hoá độ dài = 1."""
    tokens = _tokenizer(texts)
    feat = _model.encode_text(tokens)
    return feat / feat.norm(dim=-1, keepdim=True)


def tensor_to_list(vec: torch.Tensor) -> list[float]:
    """Chuyển tensor vector sang list float làm tròn 6 chữ số."""
    return [round(float(x), 6) for x in vec]


def embed_bytes(data: bytes) -> list[float]:
    """Bytes ảnh -> vector 512 số (đã chuẩn hoá độ dài = 1)."""
    return tensor_to_list(encode_image_tensor(data))


def embed_url(url: str) -> list[float]:
    """Tải ảnh từ URL rồi tạo vector 512 số."""
    return embed_bytes(fetch_image_bytes(url))


def cosine(a, b) -> float:
    """Độ giống nhau của 2 vector (1 = giống hệt)."""
    return float(np.dot(a, b))
