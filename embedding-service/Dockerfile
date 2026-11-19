FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

ARG MODEL_NAME=ViT-B-32
ARG MODEL_PRETRAINED=openai
# Tải sẵn trọng số model khi build để container khởi động không cần mạng
RUN python -c "import open_clip; open_clip.create_model_and_transforms('${MODEL_NAME}', pretrained='${MODEL_PRETRAINED}')"

COPY *.py ./

CMD ["python", "worker.py"]
