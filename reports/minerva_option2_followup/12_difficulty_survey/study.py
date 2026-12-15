"""Training and evaluation tasks. native.catalog checks these against LIBERO."""
import json
import os
from pathlib import Path

WEIGHTS = Path(os.environ.get(
    "MINERVA_WEIGHTS", Path.home() / ".cache/minerva-pilot-runtime/t05_0.54M"
))
_catalog = json.loads(Path(__file__).with_name("catalog.json").read_text())
TASKS = {t: tuple(_catalog[str(t)]) for t in (0, 5, 2)}
