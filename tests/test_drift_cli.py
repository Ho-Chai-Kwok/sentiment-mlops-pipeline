import random
from pathlib import Path

import pytest

from sentiment_pipeline.drift import load_scores, main


def write_scores(path: Path, scores: list[float]) -> Path:
    path.write_text("score\n" + "\n".join(str(s) for s in scores) + "\n", encoding="utf-8")
    return path


def test_cli_prints_verdict_and_fails_on_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = random.Random(1)
    ref = write_scores(tmp_path / "ref.csv", [rng.gauss(0.5, 0.1) for _ in range(500)])
    cur = write_scores(tmp_path / "cur.csv", [rng.gauss(0.8, 0.1) for _ in range(500)])
    main([str(ref), str(ref)])
    assert "no action needed" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main([str(ref), str(cur), "--fail-on-drift"])
    assert exc.value.code == 1
    assert "retrain recommended" in capsys.readouterr().out


def test_load_scores_rejects_missing_column(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    path.write_text("prob\n0.4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no 'score' column"):
        load_scores(path)
