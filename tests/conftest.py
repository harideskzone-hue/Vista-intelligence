"""Lets `pytest tests` run from the repo root or from face_api without setting PYTHONPATH."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# face_api goes first so `app` means the face_api/app package, not the root app.py
for _path in (_ROOT, os.path.join(_ROOT, "face_api")):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
