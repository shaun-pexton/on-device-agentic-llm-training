import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_compare():
    spec = importlib.util.spec_from_file_location("compare", ROOT / "experiments/countdown/compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_run(tmp_path, solved, val_n=None):
    run = tmp_path / "none_stock_s0"
    run.mkdir()
    settings = {} if val_n is None else {"settings": {"val_n": val_n}}
    (run / "journal.jsonl").write_text(json.dumps({"k": "meta", **settings}) + "\n")
    report = {"kind": "report", "split": "test", "evals_es": 1_000_000, "evals_agent": 0,
              "accuracy": solved.count("1") / len(solved), "solved": solved}
    (run / "metrics.jsonl").write_text(json.dumps(report) + "\n")
    return str(run), report


@pytest.mark.parametrize("val_n", [200, 500, None])
def test_shared_scores_problems_700_on_for_either_validation_split(tmp_path, val_n):
    """Test reports cover problems 200 + val_n to 2,199 (200 if unrecorded); --shared scores problems 700 on."""
    compare = load_compare()
    head = "1" * (300 if val_n in (200, None) else 0)  # problems before 700: 400-699 with 200 validation problems
    solved = head + "1" * 300 + "0" * 1200  # problems 700-999 solved, 1,000 on not
    run, report = make_run(tmp_path, solved, val_n)
    assert compare.read(run, shared=True)["final"][1] == pytest.approx(300 / 1500)
    assert compare.read(run)["final"][1] == pytest.approx(report["accuracy"])


def test_shared_refuses_a_partial_report(tmp_path):
    """With 200 validation problems, a 1,500-problem report covers problems 400-1,899, not the shared set."""
    compare = load_compare()
    run, _ = make_run(tmp_path, "0" * 300 + "1" * 1200, val_n=200)
    with pytest.raises(SystemExit, match="complete reports"):
        compare.read(run, shared=True)
