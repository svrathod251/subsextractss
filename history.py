"""
history.py
Minimal JSON-file "database" of past jobs, so the UI can list previous
runs and let the user reopen one (reload its subtitle output into the
editor) without needing a real database for a local-first tool.
"""

import json
import os
import uuid
from datetime import datetime
from typing import List, Dict, Optional

from config import OUTPUT_DIR

HISTORY_PATH = os.path.join(OUTPUT_DIR, "history.json")


def _load() -> List[Dict]:
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def _save(records: List[Dict]) -> None:
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def add_job(project_name: str, input_source: str, output_paths: Dict[str, str],
            duration: float, language: str, status: str = "completed") -> Dict:
    records = _load()
    record = {
        "id": uuid.uuid4().hex[:10],
        "project_name": project_name,
        "date": datetime.now().isoformat(timespec="seconds"),
        "input": input_source,
        "output": output_paths,
        "duration": duration,
        "language": language,
        "status": status,
    }
    records.insert(0, record)
    _save(records)
    return record


def list_jobs() -> List[Dict]:
    return _load()


def get_job(job_id: str) -> Optional[Dict]:
    for r in _load():
        if r["id"] == job_id:
            return r
    return None


def delete_job(job_id: str) -> None:
    records = [r for r in _load() if r["id"] != job_id]
    _save(records)
