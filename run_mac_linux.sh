#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Student Success Early-Warning System - designed and developed by Insaf"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.txt
python -m streamlit run app.py
