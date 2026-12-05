from pathlib import Path

import pytest

from sentiment_pipeline.data import Review, load_reviews


def write_csv(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "reviews.csv"
    path.write_text(content, encoding="utf-8")
    return path


def test_loads_numeric_and_named_labels(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "text,label\nGreat film,1\nDull plot,negative\n")
    assert load_reviews(path) == [Review("Great film", 1), Review("Dull plot", 0)]


def test_skips_rows_with_empty_text(tmp_path: Path) -> None:
    path = write_csv(tmp_path, 'text,label\n"  ",1\nLoved it,positive\n')
    assert load_reviews(path) == [Review("Loved it", 1)]


def test_unknown_label_names_the_line(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "text,label\nFine,1\nMeh,neutral\n")
    with pytest.raises(ValueError, match="line 3"):
        load_reviews(path)


def test_missing_column_is_reported(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "review,label\nGood,1\n")
    with pytest.raises(ValueError, match="text"):
        load_reviews(path)
