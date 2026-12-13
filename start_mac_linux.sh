#!/bin/sh
cd "$(dirname "$0")" || exit 1
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt && .venv/bin/python fair.py serve
