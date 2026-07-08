"""
subtitle_editor.py
Pure functions operating on the editable subtitle table (a list of
dicts: {"start": float, "end": float, "text": str}). Kept UI-agnostic
so app.py can wire them to Gradio buttons and unit tests can call them
directly.
"""

import re
from copy import deepcopy
from typing import List, Dict, Sequence


Row = Dict[str, object]  # {"start": float, "end": float, "text": str}


def merge_rows(rows: List[Row], indices: Sequence[int], separator: str = " ") -> List[Row]:
    """Merge two-or-more (typically adjacent) rows into a single row spanning
    their combined time range, concatenating text in original order."""
    if len(indices) < 2:
        return rows
    idx_sorted = sorted(indices)
    if any(i < 0 or i >= len(rows) for i in idx_sorted):
        raise IndexError("merge_rows: index out of range")

    rows = deepcopy(rows)
    merged_text = separator.join(rows[i]["text"].strip() for i in idx_sorted if rows[i]["text"])
    merged_row = {
        "start": rows[idx_sorted[0]]["start"],
        "end": rows[idx_sorted[-1]]["end"],
        "text": merged_text,
    }
    keep_set = set(idx_sorted)
    new_rows = [r for i, r in enumerate(rows) if i not in keep_set]
    insert_at = idx_sorted[0] - sum(1 for i in idx_sorted if i < idx_sorted[0])
    new_rows.insert(insert_at, merged_row)
    return new_rows


def split_row(rows: List[Row], index: int, split_char_index: int) -> List[Row]:
    """Split one row into two, dividing the text at split_char_index and
    the time proportionally to how much text falls on each side."""
    if index < 0 or index >= len(rows):
        raise IndexError("split_row: index out of range")
    rows = deepcopy(rows)
    row = rows[index]
    text = row["text"] or ""
    split_char_index = max(1, min(len(text) - 1, split_char_index)) if len(text) > 1 else 0
    if split_char_index == 0:
        return rows  # nothing sensible to split

    left_text = text[:split_char_index].strip()
    right_text = text[split_char_index:].strip()
    if not left_text or not right_text:
        return rows

    start, end = row["start"], row["end"]
    duration = max(0.01, end - start)
    ratio = len(left_text) / max(1, len(text))
    midpoint = start + duration * ratio

    left_row = {"start": start, "end": midpoint, "text": left_text}
    right_row = {"start": midpoint, "end": end, "text": right_text}

    return rows[:index] + [left_row, right_row] + rows[index + 1:]


def search_replace(rows: List[Row], find: str, replace: str,
                    use_regex: bool = False, case_sensitive: bool = False) -> List[Row]:
    rows = deepcopy(rows)
    flags = 0 if case_sensitive else re.IGNORECASE
    for row in rows:
        text = row.get("text", "") or ""
        if use_regex:
            row["text"] = re.sub(find, replace, text, flags=flags)
        else:
            if case_sensitive:
                row["text"] = text.replace(find, replace)
            else:
                pattern = re.compile(re.escape(find), flags)
                row["text"] = pattern.sub(replace, text)
    return rows


def delete_rows(rows: List[Row], indices: Sequence[int]) -> List[Row]:
    keep = set(range(len(rows))) - set(indices)
    return [rows[i] for i in sorted(keep)]


def validate_rows(rows: List[Row]) -> List[str]:
    """Return a list of human-readable problems (empty list = all clear)."""
    problems = []
    for i, row in enumerate(rows):
        start, end, text = row.get("start", 0), row.get("end", 0), row.get("text", "")
        if end <= start:
            problems.append(f"Row {i + 1}: end time ({end}) is not after start time ({start}).")
        if not text or not str(text).strip():
            problems.append(f"Row {i + 1}: text is empty.")
        if i > 0 and start < rows[i - 1].get("end", 0):
            problems.append(f"Row {i + 1}: overlaps with previous row.")
    return problems


def renumber_and_sort(rows: List[Row]) -> List[Row]:
    return sorted(deepcopy(rows), key=lambda r: r.get("start", 0))
