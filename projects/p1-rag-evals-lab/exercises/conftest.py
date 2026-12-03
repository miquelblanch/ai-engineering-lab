"""Load the repo's .env before the exercise tests are collected.

The tests skip themselves when OPENAI_API_KEY is missing, and that check
runs at import time. Reading .env here makes it independent of whether
DeepEval has loaded it yet. Variables already set in the shell win.
"""

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv(ENV_FILE)
