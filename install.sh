#!/usr/bin/env sh
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
echo "Bonsai harness ready. Start with: .venv/bin/uvicorn bonsai.harness_app:app --port 8555"
