"""
exporter.py
Renders the final, user-edited subtitle rows to SRT / WebVTT / TXT /
JSON, optionally bundling everything (plus an OCR log / processing
report) into a single ZIP.
"""

import json
import os
import zipfile
from datetime import datetime
from typing import List, Dict, Optional

from utils import seconds_to_srt_timestamp, seconds_to_vtt_timestamp

Row = Dict[str, object]


def to_srt(rows: List[Row]) -> str:
    lines = []
    for i, row in enumerate(rows, start=1):
        lines.append(str(i))
        lines.append(f"{seconds_to_srt_timestamp(row['start'])} --> {seconds_to_srt_timestamp(row['end'])}")
        lines.append(str(row.get("text", "")))
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def to_vtt(rows: List[Row]) -> str:
    lines = ["WEBVTT", ""]
    for row in rows:
        lines.append(f"{seconds_to_vtt_timestamp(row['start'])} --> {seconds_to_vtt_timestamp(row['end'])}")
        lines.append(str(row.get("text", "")))
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def to_txt(rows: List[Row]) -> str:
    return "\n".join(str(row.get("text", "")) for row in rows).strip() + "\n"


def to_json(rows: List[Row], metadata: Optional[dict] = None) -> str:
    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "metadata": metadata or {},
        "subtitles": [
            {"index": i + 1, "start": row["start"], "end": row["end"], "text": row.get("text", "")}
            for i, row in enumerate(rows)
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


FORMAT_WRITERS = {
    "srt": (to_srt, ".srt"),
    "vtt": (to_vtt, ".vtt"),
    "txt": (to_txt, ".txt"),
    "json": (to_json, ".json"),
}


def export_all(rows: List[Row], output_dir: str, basename: str,
                formats: List[str], metadata: Optional[dict] = None) -> Dict[str, str]:
    """Write each requested format to output_dir/basename.<ext>. Returns a
    dict of format -> filepath."""
    os.makedirs(output_dir, exist_ok=True)
    written = {}
    for fmt in formats:
        if fmt not in FORMAT_WRITERS:
            continue
        writer, ext = FORMAT_WRITERS[fmt]
        content = writer(rows, metadata) if fmt == "json" else writer(rows)
        path = os.path.join(output_dir, f"{basename}{ext}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        written[fmt] = path
    return written


def write_processing_report(output_dir: str, basename: str, report: dict) -> str:
    path = os.path.join(output_dir, f"{basename}_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    return path


def package_zip(filepaths: List[str], output_dir: str, basename: str) -> str:
    zip_path = os.path.join(output_dir, f"{basename}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in filepaths:
            if path and os.path.exists(path):
                zf.write(path, arcname=os.path.basename(path))
    return zip_path
