"""Load CLIP một lần và hàm tạo embedding cho ảnh."""
import io
import logging
import os
from urllib.parse import urlparse

import numpy as np
import open_clip
import requests
import torch
from PIL import Image

import config

log = logging.getLogger(__name__)


class ClipEmbedder:
    def __init__(self, model_name: str = config.MODEL_NAME, pretrained: str = config.MODEL_PRETRAINED):
        log.info("Đang load model %s (%s) trên CPU...", model_name, pretrained)
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device="cpu"
        )
        self.model.eval()
        self.session = requests.Session()
        log.info("Load model xong")

    def load_image(self, image_url: str) -> Image.Image:
        if not image_url:
            raise ValueError("image_url rỗng")
        scheme = urlparse(image_url).scheme.lower()
        if scheme in ("http", "https"):
            resp = self.session.get(image_url, timeout=config.DOWNLOAD_TIMEOUT)
            resp.raise_for_status()
            data = resp.content
        else:
            # Hỗ trợ thêm đường dẫn file local (file:///... hoặc /path/...)
            path = urlparse(image_url).path if scheme == "file" else image_url
            with open(path, "rb") as f:
                data = f.read()
        img = Image.open(io.BytesIO(data))
        img.load()  # ép decode ngay để phát hiện ảnh hỏng
        return img.convert("RGB")

    @torch.no_grad()
    def embed_image(self, img: Image.Image) -> np.ndarray:
        tensor = self.preprocess(img).unsqueeze(0)
        feats = self.model.encode_image(tensor)
        feats = feats / feats.norm(dim=-1, keepdim=True)  # L2-normalize
        vec = feats[0].cpu().numpy().astype(np.float32)
        if vec.shape[0] != config.EMBEDDING_DIM:
            raise ValueError(f"Embedding có {vec.shape[0]} chiều, cần {config.EMBEDDING_DIM}")
        return vec

    def embed_url(self, image_url: str) -> np.ndarray:
        return self.embed_image(self.load_image(image_url))
