#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH=.
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python training/prepare.py
python training/stratify.py
python training/check_data.py
python training/features.py
python training/fit.py
python evaluation/compare.py
python evaluation/additional.py
python training/evaluate.py
