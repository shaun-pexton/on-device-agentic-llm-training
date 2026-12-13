"""Run via scripts/reproduce.sh, which installs the dependencies for the selected experiment."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "results"
PYTHON = sys.executable
STOCK = "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4"


def run(*args, **env):
    subprocess.run(args, cwd=ROOT, env={**os.environ, **env}, check=True)


def draw_figures(countdown, lamp, allocation, out, autoscale=False):
    for name, data in (("countdown", countdown), ("lamp", lamp), ("allocation", allocation)):
        options = ["--autoscale"] if autoscale and name != "allocation" else []
        run(PYTHON, RELEASE / f"plot_{name}.py", data, out / f"{name}.png", *options)


def quick(work):
    work.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="quick-", dir=work))
    print(f"CPU training and figures: {out}", flush=True)
    run(PYTHON, "-m", "agentzo", "toy", "--agent", "bandit", "--run-dir", out / "toy")
    run(PYTHON, "-m", "agentzo", "toy", "--replay", out / "toy")
    draw_figures(RELEASE / "countdown.json", RELEASE / "lamp.json", ROOT / "quant/planA/alloc.json", out)
    return out


def paper_inputs(work):
    import torch
    from agentzo.agent_claude_code import ClaudeCodeClient
    from agentzo.upstream import QES_COMMIT
    from huggingface_hub import hf_hub_download

    if not torch.cuda.is_available():
        raise SystemExit("paper requires a CUDA-enabled NVIDIA GPU visible to PyTorch.")
    config = work / "claude" / "preflight"
    config.mkdir(parents=True, exist_ok=True)
    # The launchers give each run its own Claude configuration directory.
    previous_config = os.environ.get("CLAUDE_CONFIG_DIR")
    os.environ.setdefault("CLAUDE_CONFIG_DIR", str(config))
    try:
        ClaudeCodeClient().preflight()
    finally:
        if previous_config is None:
            os.environ.pop("CLAUDE_CONFIG_DIR")

    if os.environ.get("C4"):
        c4 = Path(os.environ["C4"]).resolve()
        if not c4.is_file() or not c4.stat().st_size:
            raise SystemExit(f"C4 must point to the calibration shard: {c4}")
    else:
        c4 = hf_hub_download("allenai/c4", "en/c4-train.00000-of-01024.json.gz", repo_type="dataset")

    qes = work / "third_party/qes"
    if not qes.is_dir():
        qes = Path(os.environ.get("AGENTZO_QES_DIR", ROOT / "third_party/qes")).resolve()
    revision = subprocess.run(["git", "-C", qes, "rev-parse", "HEAD"], capture_output=True, text=True)
    if revision.returncode or revision.stdout.strip() != QES_COMMIT:
        qes = work / "third_party/qes"
        run("scripts/fetch_upstream.sh", DEST=str(qes))
    os.environ["AGENTZO_QES_DIR"] = str(qes)
    lamp = Path(os.environ.get("LAMP_DIR", work / "data/LaMP_2")).resolve()
    run("scripts/fetch_lamp.sh", DEST=str(lamp), TASK="LaMP_2", SPLIT="dev")
    return str(c4), lamp


def finished(directory):
    from agentzo.journal import Journal

    journal = directory / "journal.jsonl"
    if not journal.exists():
        return False
    records = Journal.load(journal, tolerate_cut_tail=True)
    return bool(records and records[-1]["k"] == "end")


def paper(work):
    out = work / "results"
    if out.exists():
        expected = ("countdown.json", "lamp.json", "lamp_baseline.json", "countdown.png", "lamp.png",
                    "allocation.png", "lamp_accuracy.png", "lamp_macro_f1.png")
        if any(not (out / name).is_file() or not (out / name).stat().st_size for name in expected):
            raise SystemExit(f"Incomplete results in {out}. Move that directory aside and rerun to regenerate them.")
        print(f"Found completed results in {out}. Choose a new work directory for a fresh experiment.")
        return out

    # Use the published files only to select configurations. Every measurement below comes from a new run.
    countdown_grid = json.loads((RELEASE / "countdown.json").read_text())
    lamp_grid = json.loads((RELEASE / "lamp.json").read_text())
    users = lamp_grid["users"]
    c4, lamp = paper_inputs(work)
    env = {"WORK": str(work), "PY": PYTHON, "C4": c4, "LAMP_DIR": str(lamp)}
    print("Building the Countdown and LaMP checkpoints", flush=True)
    run("quant/planA/build.sh", **env, OUT=str(work))
    run("quant/lamp/build.sh", **env, OUT=str(work / "lampq"),
        QUESTIONS=str(lamp / "dev_questions.json"), EVAL_USERS=",".join(users))

    models = {"stock": STOCK, "gptq": work / "lampq/ckpt/gptq", "planA": work / "ckpt/planA"}
    # The summarizers scan directories. Give them only the requested runs, even if other seeds exist.
    with tempfile.TemporaryDirectory(dir=work, prefix=".summarize-") as tmp:
        stage = Path(tmp)
        for task in ("countdown", "lamp"):
            (stage / task).mkdir()

        def train(task, name, *args):
            directory = work / task / name
            if not finished(directory):
                print(f"Training {name}", flush=True)
                run(f"experiments/{task}/run.sh", *args, **env)
                if not finished(directory):
                    raise SystemExit(f"{name} has no finished journal. Check {directory} and rerun paper.")
            (stage / task / name).symlink_to(directory, target_is_directory=True)

        for arm, runs in countdown_grid.items():
            model = models[arm.split("_")[1]]
            for name in sorted(runs):
                seed = name.removeprefix(f"{arm}_s")
                train("countdown", name, arm, model, seed)
        for arm, config in lamp_grid["arms"].items():
            for user in users:
                for seed in config["seeds"]:
                    train("lamp", f"{arm}-u{user}-s{seed}", arm, user, str(seed))

        summary = stage / "results"
        summary.mkdir()
        countdown = summary / "countdown.json"
        run(PYTHON, "experiments/countdown/compare.py", "--root", stage / "countdown", "--shared", "--json", countdown)
        run(PYTHON, "experiments/lamp/lamp_figures.py", stage / "lamp", summary,
            "--questions", lamp / "dev_questions.json", "--outputs", lamp / "dev_outputs.json")
        lamp_result = summary / "lamp.json"
        (summary / "table.json").rename(lamp_result)
        (summary / "baseline.json").rename(summary / "lamp_baseline.json")
        allocation = work / "planA/alloc.json"
        draw_figures(countdown, lamp_result, allocation, summary, autoscale=True)
        summary.rename(out)
    return out


if __name__ == "__main__":
    mode, parent = sys.argv[1:]
    parent = Path(parent).resolve()
    if mode == "quick":
        result = quick(parent)
    elif mode == "paper":
        import fcntl

        workspace = parent / "paper"
        workspace.mkdir(parents=True, exist_ok=True)
        print(f"Paper run directory: {workspace}", flush=True)
        with (workspace / ".reproduce.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"A paper run is already using {workspace}.")
            os.environ["PATH"] = str(Path(PYTHON).parent) + os.pathsep + os.environ["PATH"]
            try:
                result = paper(workspace)
            except (RuntimeError, subprocess.CalledProcessError) as e:
                raise SystemExit(str(e))
    else:
        raise SystemExit("Choose quick or paper.")
    print(f"Results: {result}")
