#!/bin/zsh
set -eu
APP_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$APP_DIR"
exec "$APP_DIR/.venv_app/bin/python" -m streamlit run "$APP_DIR/app.py" --server.address 127.0.0.1 --browser.gatherUsageStats false
