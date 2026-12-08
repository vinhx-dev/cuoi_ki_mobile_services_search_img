#!/usr/bin/env bash
# Chạy toàn bộ: tạo/sửa venv, cài thư viện (nếu cần), chạy worker + API.
set -e
cd "$(dirname "$0")"

# Venv hỏng (do di chuyển thư mục) hoặc chưa có -> tạo lại
if ! .venv/bin/python -c "import sys" >/dev/null 2>&1 || \
   ! head -1 .venv/bin/pip 2>/dev/null | grep -q "$PWD/.venv"; then
  echo ">> Tạo lại .venv"
  rm -rf .venv
  python3 -m venv .venv
fi
source .venv/bin/activate

# Cài thư viện nếu requirements.txt thay đổi
STAMP=.venv/.installed
if [ ! -f "$STAMP" ] || [ requirements.txt -nt "$STAMP" ]; then
  echo ">> Cài thư viện"
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  touch "$STAMP"
fi

# Chạy worker nền + API; Ctrl+C dừng cả hai
python -m worker.main &
WORKER_PID=$!
trap 'kill $WORKER_PID 2>/dev/null' EXIT INT TERM

uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8082}"
