#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH=.
export PLACECHECK_CAMERA_INDEX="${PLACECHECK_CAMERA_INDEX:-0}"
export PLACECHECK_TZ="${PLACECHECK_TZ:-America/New_York}"
exec python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8510 --server.fileWatcherType none
