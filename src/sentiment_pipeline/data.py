"""Loading labelled reviews from CSV."""

import csv
from dataclasses import dataclass
from pathlib import Path

LABELS = ("negative", "positive")


@dataclass(frozen=True)
class Review:
    """One labelled review: the raw text and 0 (negative) or 1 (positive)."""

    text: str
    label: int


def load_reviews(path: Path) -> list[Review]:
    """Read a CSV with `text` and `label` columns into a list of reviews.

    Labels may be written as 0/1 or as "negative"/"positive". Rows with empty
    text are skipped; an unknown label raises ValueError naming the line.
    """
    reviews: list[Review] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {"text", "label"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing column(s): {', '.join(sorted(missing))}")
        for row in reader:
            text = row["text"].strip()
            if not text:
                continue
            reviews.append(Review(text=text, label=_parse_label(row["label"], reader.line_num)))
    return reviews


def _parse_label(raw: str, line: int) -> int:
    value = raw.strip().lower()
    if value in {"0", "1"}:
        return int(value)
    if value in LABELS:
        return LABELS.index(value)
    raise ValueError(f"line {line}: unknown label {raw!r}")
