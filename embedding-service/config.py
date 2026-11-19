"""Cấu hình đọc từ biến môi trường."""
import os


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


DATABASE_URL = os.getenv("DATABASE_URL", "")
MODEL_NAME = os.getenv("MODEL_NAME", "ViT-B-32")
MODEL_PRETRAINED = os.getenv("MODEL_PRETRAINED", "openai")
RESCAN_INTERVAL = _int("RESCAN_INTERVAL", 60)          # giây
DOWNLOAD_TIMEOUT = _int("DOWNLOAD_TIMEOUT", 10)        # giây
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
EMBEDDING_DIM = 512
NOTIFY_CHANNEL = "new_product"
