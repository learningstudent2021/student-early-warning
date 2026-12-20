"""Inject the exported model into the app page.

Run from the repo root after train.py:  python src/build_app.py
Writes app/student-early-warning-app.html (a copy is published on the portfolio site).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
model = json.loads((ROOT / "app" / "model.json").read_text())
html = (ROOT / "app" / "template.html").read_text()
html = html.replace("__MODEL__", json.dumps(model, separators=(",", ":")))
(ROOT / "app" / "student-early-warning-app.html").write_text(html)
print("wrote app/student-early-warning-app.html", len(html), "chars")
