import json
from pathlib import Path

import pytest


def test_paper_resumes_and_scores_the_published_grid(tmp_path, monkeypatch):
    """Stand in for the GPU jobs and exercise both real aggregators and all five figure exports."""
    pytest.importorskip("matplotlib")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import reproduce

    work = tmp_path / "paper [test]"
    work.mkdir()
    users = ["81253", "81305", "81399", "81554", "81723"]
    questions = [{"id": u, "input": "tags: [a, b] description: movie",
                  "profile": [{"id": f"{u}-{i}", "description": "movie", "tag": "a", "date": "2024-01-01"}
                              for i in range(40)]} for u in users]
    (work / "dev_questions.json").write_text(json.dumps(questions))
    (work / "dev_outputs.json").write_text(json.dumps({"golds": []}))
    monkeypatch.setattr(reproduce, "paper_inputs", lambda _: ("calibration.gz", work))
    # Unselected jobs would break the aggregators if they were picked up.
    for name in ("countdown/agent_gptq_s9", "lamp/stock-none-u81253-s1"):
        extra = work / name
        extra.mkdir(parents=True)
        (extra / "journal.jsonl").write_text('{"k":"end"}\n')

    calls = []
    real_run = reproduce.run

    def run(command, *args, **env):
        if command == "quant/planA/build.sh":
            allocation = Path(env["OUT"]) / "planA"
            allocation.mkdir(exist_ok=True)
            (allocation / "alloc.json").write_bytes((root / "quant/planA/alloc.json").read_bytes())
            return
        if command == "quant/lamp/build.sh":
            assert Path(env["OUT"]) == work / "lampq"
            assert set(env["EVAL_USERS"].split(",")) == set(users)
            assert Path(env["QUESTIONS"]) == work / "dev_questions.json"
            return
        if command not in ("experiments/countdown/run.sh", "experiments/lamp/run.sh"):
            return real_run(command, *args, **env)

        arm, model_or_user, seed = args
        if command == "experiments/countdown/run.sh":
            models = {"stock": reproduce.STOCK, "gptq": work / "lampq/ckpt/gptq", "planA": work / "ckpt/planA"}
            assert model_or_user == models[arm.split("_")[1]]
            path = work / "countdown" / f"{arm}_s{seed}"
            budget = 1_000_000
        else:
            path = work / "lamp" / f"{arm}-u{model_or_user}-s{seed}"
            budget = 100_000
        path.mkdir(parents=True, exist_ok=True)
        journal = path / "journal.jsonl"
        calls.append(path)
        journal.write_text(json.dumps({"k": "meta", "max_evals": budget}) + "\n")
        if len(calls) == 2:
            raise RuntimeError("interrupted training")
        report = {"kind": "report", "split": "test", "evals_agent": 0, "accuracy": 0,
                  "solved": "0" * 300 + "1" * 1500, "macro_f1": 0.3, "choice_accuracy": 0.4}
        step = {"kind": "es", "it": 0, "iteration_s": 3600, "tokens_per_eval": 32}
        rows = [dict(report, evals_es=0), step, dict(report, evals_es=budget)]
        (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with journal.open("a") as log:
            log.write('{"k":"end"}\n')

    monkeypatch.setattr(reproduce, "run", run)
    with pytest.raises(RuntimeError, match="interrupted training"):
        reproduce.paper(work)
    assert not (work / "results").exists()
    out = reproduce.paper(work)
    assert len(calls) == 64 and len(set(calls)) == 63
    assert calls[1] == calls[2]
    countdown = json.loads((out / "countdown.json").read_text())
    assert len(countdown) == 6
    for arm, runs in countdown.items():
        assert set(runs) == {f"{arm}_s{i}" for i in range(3)}
        assert all(r["final"] == [1_000_000, 1, 1] for r in runs.values())
    lamp = json.loads((out / "lamp.json").read_text())
    assert lamp["users"] == users and len(lamp["arms"]) == 5
    for arm, data in lamp["arms"].items():
        assert data["seeds"] == ([0] if arm == "stock-none" else [0, 1])
        assert data["accuracy"]["final_mean"] == pytest.approx(0.4)
    assert {p.stem for p in out.glob("*.png")} == {
        "countdown", "lamp", "allocation", "lamp_accuracy", "lamp_macro_f1"}
    assert reproduce.paper(work) == out and len(calls) == 64
