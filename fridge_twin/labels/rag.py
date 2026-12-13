"""Put ambiguous cases to the ELOG RAG (`Data_Analaysis/ask_elog.py`) and cache the answers.

Each question costs a Claude Code turn on the user's subscription, so questions are only asked with
`--ask-rag`, and answers are cached in `rag_answers.json` (keyed by case id and question text) and
reused on every later run. By default the RAG is run with `--no-log`, so nothing is written to the
Data_Analaysis research log; `--rag-log` lets it log the Q&A there as usual.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def _key(case_id: str, question: str) -> str:
    return f"{case_id}::{question}"


class RagCache:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, dict] = json.loads(path.read_text()) if path.exists() else {}

    def get(self, case_id: str, question: str) -> dict | None:
        return self.data.get(_key(case_id, question))

    def put(self, case_id: str, question: str, answer: str, asked_at: str) -> None:
        self.data[_key(case_id, question)] = dict(case_id=case_id, question=question, answer=answer,
                                                 asked_at=asked_at)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1))


def ask(root: Path, question: str, effort: str = "medium", log: bool = False, timeout_s: int = 900) -> str:
    cmd = [str(root / "ask_elog.py"), "--effort", effort]
    if not log:
        cmd.append("--no-log")
    cmd.append(question)
    res = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout_s)
    if res.returncode != 0:
        raise RuntimeError(f"ask_elog.py failed ({res.returncode}): {res.stderr.strip()[-500:]}")
    return res.stdout.strip()
