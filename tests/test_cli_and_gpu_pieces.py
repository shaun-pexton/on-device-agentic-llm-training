"""The command line, and the parts of the GPU path that can be exercised without a GPU."""
import json
from types import SimpleNamespace

import pytest
import torch

from agentzo.backends.vllm_store import WorkerCodeStore
from agentzo.cli import main
from agentzo.journal import Journal

from conftest import packed_modules


def run_cli(capsys, *argv):
    main([str(a) for a in argv])
    lines = capsys.readouterr().out.splitlines()
    return {line.split()[0]: json.loads(line.split(maxsplit=1)[1]) for line in lines
            if line.split()[0] in ("base", "trained", "replayed") and "{" in line}, lines


def test_cli_trains_refuses_to_overwrite_and_replays(tmp_path, capsys):
    run = tmp_path / "run"
    quick = ("--iters", 3, "--population", 8, "--train-batch", 32, "--report-n", 64)
    out, _ = run_cli(capsys, "toy", *quick, "--toy-seed", 5, "--seed", 2, "--run-dir", run)
    assert out["trained"]["it"] == 3 and out["trained"]["reward"] != out["base"]["reward"]
    saved = (run / "journal.jsonl").read_bytes()
    assert Journal.load(run / "journal.jsonl")[0]["settings"]["toy_seed"] == 5

    for again in (("toy", *quick, "--run-dir", run),              # same directory
                  ("toy", "--iters", 0, "--run-dir", run),        # "just measure the base model"
                  ("toy", "--population", 7, "--run-dir", run)):  # an invalid setting
        with pytest.raises(SystemExit):
            run_cli(capsys, *again)
        assert (run / "journal.jsonl").read_bytes() == saved

    # Replay reads the base model seed from the journal and verifies the weight checksums.
    replayed, lines = run_cli(capsys, "toy", "--replay", run, "--report-n", 64)
    assert replayed["replayed"]["reward"] == out["trained"]["reward"]
    assert any("3 iteration(s), 2 fingerprint(s) verified" in line for line in lines)
    assert not any("WARNING" in line for line in lines)

    with pytest.raises(SystemExit):
        run_cli(capsys, "countdown", "--replay", run)

    run_cli(capsys, "toy", *quick, "--run-dir", run, "--overwrite")
    assert (run / "journal.jsonl").read_bytes() != saved


def test_cli_replay_flags_an_unfinished_run(tmp_path, capsys):
    run = tmp_path / "run"
    run_cli(capsys, "toy", "--iters", 4, "--population", 8, "--train-batch", 32, "--run-dir", run)
    journal = run / "journal.jsonl"
    journal.write_text("".join(line + "\n" for line in journal.read_text().splitlines()[:5]))  # died after 2 steps
    _, lines = run_cli(capsys, "toy", "--replay", run, "--report-n", 64)
    assert any("WARNING" in line and "2 iteration(s)" in line for line in lines)


def test_cli_max_evals(tmp_path, capsys):
    out, lines = run_cli(capsys, "toy", "--iters", 50, "--population", 8, "--train-batch", 32,
                         "--max-evals", 2 * 8 * 32, "--report-n", 64)
    assert out["trained"]["it"] == 2 and any("stopping before iteration 2" in line for line in lines)


#### ---- GPU path, CPU-testable parts ---- ####


def test_code_store_refuses_kernels_other_than_marlin(upstream):
    def modules(kernel_name):
        mods = packed_modules({"a": (4, 8)})
        mods["a"].quant_method = SimpleNamespace(kernel=type(kernel_name, (), {})())
        return mods

    WorkerCodeStore(upstream.Worker(modules("MarlinLinearKernel")))
    WorkerCodeStore(upstream.Worker(packed_modules({"a": (4, 8)})))  # stand-ins without a kernel are accepted
    with pytest.raises(RuntimeError, match="MacheteLinearKernel"):
        WorkerCodeStore(upstream.Worker(modules("MacheteLinearKernel")))


def test_countdown_scoring_and_splits(upstream):
    pytest.importorskip("pandas")  # the original QES scorer imports it
    from agentzo.tasks.countdown import CountdownTask

    task = CountdownTask(tokenizer=None)
    sizes = {s: len(task.examples(s)) for s in ("train", "val", "test")}
    assert sizes == {"train": 200, "val": 500, "test": 1500}
    ids = [e["id"] for s in sizes for e in task.examples(s)]
    assert len(set(ids)) == 2200
    # runs recorded before the setting used 200 validation problems; their test set contains the new one
    old = CountdownTask(tokenizer=None, n_val=200)
    assert len(old.examples("test")) == 1800 and old.examples("test")[300:] == task.examples("test")
    assert old.examples("val") == task.examples("val")[:200]
    with pytest.raises(ValueError):
        CountdownTask(tokenizer=None, n_val=2000)

    example = task.examples("train")[0]

    def answer(expr):
        return f" some reasoning </think>\n<answer>{expr}</answer>"

    assert task.score(example, answer(example["solution"])) == (pytest.approx(1.1), True)
    assert task.score(example, answer("1 + 1")) == (pytest.approx(0.1), False)
    assert task.score(example, "no tags at all") == (0.0, False)

    # `2**3` is not a Countdown expression. The original QES scorer accepts it. Ours rejects it.
    power = {"id": -1, "numbers": [2, 3], "target": "8"}
    assert task._reward(task._prefix + answer("2**3"), [2, 3], "8")["reward_info"]["answer_reward"] == 1.0
    assert task.score(power, answer("2**3")) == (pytest.approx(0.1), False)
    assert task.score({"id": -2, "numbers": [7, 2], "target": "3"}, answer("7//2")) == (pytest.approx(0.1), False)
    assert "solution" not in task.describe(example, answer("1 + 1"))


#### ---- likelihood scoring and LaMP ---- ####


def test_target_logprobs_scores_only_the_target_tokens():
    from agentzo.backends.scoring import target_logprobs

    def entry(token, logprob, rank, top=None):
        d = {token: SimpleNamespace(logprob=logprob, rank=rank)}
        if top is not None:
            d[top] = SimpleNamespace(logprob=-0.01, rank=1)
        return d

    tokens = [5, 6, 7, 8, 9]  # three prompt tokens, then a two-token target
    logprobs = [None, entry(6, -9.0, 40, top=1), entry(7, -9.0, 40, top=1), entry(8, -0.5, 1), entry(9, -1.5, 1)]
    assert target_logprobs(logprobs, tokens, 2) == {"logprob": -1.0, "match": True}
    logprobs[4] = entry(9, -3.5, 2, top=3)  # the last target token was only the model's second choice
    assert target_logprobs(logprobs, tokens, 2) == {"logprob": -2.0, "match": False}
    for bad in (lambda: target_logprobs(logprobs, tokens, 0), lambda: target_logprobs(logprobs, tokens, 5),
                lambda: target_logprobs(logprobs[:4], tokens, 2), lambda: target_logprobs(None, tokens, 2)):
        with pytest.raises(ValueError):
            bad()


class CharTokenizer:
    """Stands in for a chat tokenizer: one token per character."""

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        return "<user>" + messages[0]["content"] + "<assistant>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_lamp_user_task_splits_one_history_in_time_and_scores_by_likelihood(tmp_path):
    from agentzo import ESConfig, Runtime
    from agentzo.runtime import Backend
    from agentzo.tasks.lamp import LampUserTask

    ask = "Which tag does this movie relate to among the following tags? tags: [comedy, classic] description: "
    # ids run against the dates, so ordering by id (or by position in the file) would get the time split wrong
    history = [{"id": str(900 - i), "tag": "classic" if i % 3 else "comedy", "description": f"film number {i}",
                "date": f"20{10 + i // 12:02d}-{1 + i % 12:02d}-01"} for i in range(60)]
    questions = [{"id": "7", "input": ask + "a short one", "profile": history[:5]},
                 {"id": "42", "input": ask + "the query film", "profile": history[::-1]}]  # stored newest first
    (tmp_path / "q.json").write_text(json.dumps(questions))
    (tmp_path / "o.json").write_text(json.dumps({"task": "LaMP_2", "golds": [{"id": "42", "output": "comedy"}]}))

    task = LampUserTask(CharTokenizer(), tmp_path / "q.json", tmp_path / "o.json")
    assert task.user == "42" and task.mode == "loglik"
    train, val, test = (task.examples(s) for s in ("train", "val", "test"))
    assert (len(train), len(val), len(test)) == (42, 9, 10)
    dates = [e["date"] for e in train + val + test[:-1]]
    assert dates == sorted(dates) and train[0]["prompt"] == ask + "film number 0" and train[0]["target"] == "comedy"
    assert test[-1] == {"id": "42/query", "prompt": ask + "the query film", "target": "comedy", "date": None}
    prompt_ids, target_ids = task.to_input(train[0])
    assert "".join(map(chr, prompt_ids)) == f"<user>{ask}film number 0<assistant>" and target_ids == [ord(c) for c in "comedy"]
    # always "classic" on test (6 classic, 4 comedy): F1 0.75 for classic and 0 for comedy
    assert task.majority_baseline() == {"label": "classic", "train": pytest.approx(28 / 42), "val": pytest.approx(6 / 9),
                                        "test": pytest.approx(0.6),
                                        "macro_f1": {"train": pytest.approx(0.4), "val": pytest.approx(0.4),
                                                     "test": pytest.approx(0.375)}}

    class Stopping(CharTokenizer):
        eos_token_id = 0

    # With an end-of-turn token the target is "the label, then stop", so a longer answer is not a match.
    assert LampUserTask(Stopping(), tmp_path / "q.json").to_input(train[0])[1] == [ord(c) for c in "comedy"] + [0]

    for bad_date in (None, "5/3/2012", "2012-5-3"):
        broken = json.loads(json.dumps(questions))
        broken[1]["profile"][7]["date"] = bad_date
        (tmp_path / "bad.json").write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            LampUserTask(CharTokenizer(), tmp_path / "bad.json")

    with pytest.raises(ValueError, match="at least 40"):
        LampUserTask(CharTokenizer(), tmp_path / "q.json", user="7")
    with pytest.raises(ValueError, match="no entry"):
        LampUserTask(CharTokenizer(), tmp_path / "q.json", user="nobody")

    class Scorer(Backend):
        """Test backend that scores likelihoods and assigns the highest score to the `comedy` target."""

        def __init__(self):
            from agentzo.backends.toy import ToyBackend
            self.toy, self.requests = ToyBackend(), 0

        def engine(self, method, **kwargs):
            return self.toy.engine(method, **kwargs)

        def run(self, inputs):
            raise AssertionError("a likelihood task must not be sent to generation")

        def loglik(self, requests):
            self.requests += len(requests)
            comedy = [ord(c) for c in "comedy"]
            return [{"logprob": -0.1 if t == comedy else -2.0, "match": t == comedy} for _, t in requests], 123

        def memory(self):
            return self.toy.memory()

    backend = Scorer()
    rt = Runtime(backend, task, ESConfig(sigma=0.2, alpha=0.01, population=4, train_batch=8))
    report = rt.report("test")
    n_comedy = sum(e["target"] == "comedy" for e in test)
    assert report["accuracy"] == n_comedy / 10 and report["reward"] == pytest.approx((-0.1 * n_comedy - 2.0 * (10 - n_comedy)) / 10)
    # the report: 10 test examples, then each of the 2 tags scored per example for the tag-choice metrics
    assert rt.es_step()["train_batch"] == 8 and backend.requests == 10 + 10 * 2 + 4 * 8 and rt.tokens["es"] == 4 * 123
    assert rt.call("evaluate", {"split": "val", "n": 9})["ok"]
    failure = rt.call("inspect", {"what": "failures", "n": 1})["failures"][0]
    assert failure["target"] == "classic" and failure["logprob_per_token"] == -2.0


def test_lamp_user_has_all_their_queries_and_reports_tag_choice_metrics(tmp_path):
    from agentzo import ESConfig, Runtime
    from agentzo.runtime import Backend
    from agentzo.tasks.lamp import LampUserTask, macro_f1

    ask = "Which tag does this movie relate to among the following tags? tags: [comedy, classic, sci-fi] description: "
    history = [{"id": str(i), "tag": ["classic", "comedy", "sci-fi"][i % 3 if i % 2 else 0], "description": f"film {i}",
                "date": f"20{10 + i // 12:02d}-{1 + i % 12:02d}-01"} for i in range(60)]
    # The file has one entry per query: entries 42 and 43 are one user (the same history, in another order).
    questions = [{"id": "42", "input": ask + "query one", "profile": history},
                 {"id": "43", "input": ask + "query two", "profile": history[::-1]},
                 {"id": "44", "input": ask + "someone else", "profile": history[:-1]}]
    (tmp_path / "q.json").write_text(json.dumps(questions))
    golds = [{"id": "42", "output": "comedy"}, {"id": "43", "output": "sci-fi"}, {"id": "44", "output": "classic"}]
    (tmp_path / "o.json").write_text(json.dumps({"task": "LaMP_2", "golds": golds}))

    task = LampUserTask(CharTokenizer(), tmp_path / "q.json", tmp_path / "o.json", user="43")
    assert task.queries == ["42", "43"] and task.labels == ["comedy", "classic", "sci-fi"]
    test = task.examples("test")
    assert [e["id"] for e in test[-2:]] == ["42/query", "43/query"] and test[-1]["target"] == "sci-fi"
    base = task.majority_baseline()
    gold = [e["target"] for e in test]
    assert base["label"] == "classic" and base["macro_f1"]["test"] == pytest.approx(macro_f1(gold, ["classic"] * len(gold)))
    assert macro_f1(["a", "a", "b"], ["a", "a", "a"]) == pytest.approx((0.8 + 0.0) / 2)

    class Scorer(Backend):
        """Scores likelihoods only; prefers "sci-fi" for films whose number ends in 1, "comedy" otherwise."""

        def __init__(self):
            from agentzo.backends.toy import ToyBackend
            self.toy, self.requests = ToyBackend(), 0

        def engine(self, method, **kwargs):
            return self.toy.engine(method, **kwargs)

        def run(self, inputs):
            raise AssertionError("a likelihood task must not be sent to generation")

        def loglik(self, requests):
            self.requests += len(requests)
            out = []
            for p, t in requests:
                prompt, label = "".join(map(chr, p)), "".join(map(chr, t))
                liked = "sci-fi" if prompt.endswith("1<assistant>") else "comedy"
                out.append({"logprob": -0.1 if label == liked else -3.0, "match": label == liked})
            return out, 1

        def memory(self):
            return self.toy.memory()

    backend = Scorer()
    report = Runtime(backend, task, ESConfig(population=4, train_batch=8)).report("test")
    predicted = ["sci-fi" if e["prompt"].endswith("1") else "comedy" for e in test]
    assert [task.labels[i] for i in report["predicted"]] == predicted
    assert report["choice_accuracy"] == pytest.approx(sum(g == p for g, p in zip(gold, predicted)) / len(gold))
    assert report["macro_f1"] == pytest.approx(macro_f1(gold, predicted))
    assert backend.requests == len(test) * 4  # one for the report's own scoring, one per label


def test_cli_agents_and_resume(tmp_path, capsys):
    quick = ("--population", 8, "--train-batch", 32, "--report-n", 64)
    whole, cut = tmp_path / "whole", tmp_path / "cut"
    out, _ = run_cli(capsys, "toy", *quick, "--iters", 12, "--agent", "bandit", "--agent-every", 3, "--run-dir", whole)
    run_cli(capsys, "toy", *quick, "--iters", 12, "--max-evals", 5 * 8 * 32, "--agent", "bandit", "--agent-every", 3,
            "--run-dir", cut)  # stops after 5 of 12 iterations
    meta = Journal.load(cut / "journal.jsonl")[0]
    assert (meta["agent"], meta["settings"]["agent_every"], meta["settings"]["iters"]) == ("bandit", 3, 12)
    assert meta["max_evals"] == 5 * 8 * 32 and meta["memory_budget_bytes"] == 5 * 1024**3

    # Resume rejects changes to these settings.
    for flags in (("--agent", "cosine"), ("--seed", 9), ("--population", 16), ("--budget-gb", 2)):
        with pytest.raises(SystemExit, match="differ from its journal"):
            run_cli(capsys, "toy", "--resume", "--run-dir", cut, *flags)

    # Nothing but the directory and a larger budget: the agent, its schedule and the reporting come from the journal.
    resumed, lines = run_cli(capsys, "toy", "--resume", "--run-dir", cut, "--max-evals", 10**9)
    assert any("resumed  at iteration 5" in line for line in lines)
    assert resumed["trained"]["it"] == 12 and resumed["trained"]["reward"] == out["trained"]["reward"]
    assert resumed["trained"]["n"] == 64  # --report-n was remembered
    assert Journal.load(cut / "journal.jsonl")[-1]["k"] == "end"

    with pytest.raises(SystemExit, match="no journal"):
        run_cli(capsys, "toy", "--resume", "--run-dir", tmp_path / "nowhere")
    with pytest.raises(SystemExit, match="needs --run-dir"):
        run_cli(capsys, "toy", "--resume")

    cosine, _ = run_cli(capsys, "toy", *quick, "--iters", 6, "--agent", "cosine", "--agent-every", 2)
    assert cosine["trained"]["it"] == 6

    # The agent's turn spacing and token budget may change on resume; the change is journaled and kept.
    spaced = tmp_path / "spaced"
    run_cli(capsys, "toy", *quick, "--iters", 12, "--max-evals", 4 * 8 * 32, "--agent", "cosine", "--agent-every", 1,
            "--agent-total-tokens", 1000, "--run-dir", spaced)
    _, lines = run_cli(capsys, "toy", "--resume", "--run-dir", spaced, "--max-evals", 8 * 8 * 32, "--agent-every", 2,
                       "--agent-total-tokens", 0)
    records = Journal.load(spaced / "journal.jsonl")
    assert [r for r in records if r["k"] == "settings"] == [{"k": "settings", "it": 4, "agent_every": 2,
                                                             "agent_total_tokens": 0}]
    run_cli(capsys, "toy", "--resume", "--run-dir", spaced, "--max-evals", 10**9)  # no flags: the change holds
    assert len([r for r in Journal.load(spaced / "journal.jsonl") if r["k"] == "settings"]) == 1


def test_code_store_reports_scale_statistics_in_any_order(upstream):
    from agentzo.qes import QESEngine

    mods = packed_modules({"a": (4, 8), "b": (4, 8)})
    mods["a"].scales = torch.tensor([[0.01] * 9 + [0.05]])  # one outlier among ten scales
    store = WorkerCodeStore(upstream.Worker(mods))
    stats = {s["name"]: s for s in QESEngine(store).stats(["a", "b"])}
    assert stats["a"]["scale_spread"] == pytest.approx(5.0) and stats["a"]["scale_outlier_frac"] == pytest.approx(0.1)
    assert "scale_spread" not in stats["b"]  # no scales on that stand-in: nothing is invented
    mods["a"].scales = mods["a"].scales.flip(1)  # a different order of the same scales
    assert store.extra_stats("a")["scale_spread"] == pytest.approx(5.0)


def test_cli_llm_agent_is_checked_before_anything_is_loaded_and_gets_its_flags(tmp_path, capsys, monkeypatch):
    import agentzo.agent_anthropic as provider
    from agentzo.agent_llm import Reply

    built = []

    class FakeClaude:
        def __init__(self, model, effort=None, max_tokens=None):
            built.append({"model": model, "effort": effort, "max_tokens": max_tokens})
            self.fail = model == "no-such-model"

        def preflight(self):
            if self.fail:
                raise RuntimeError("the Anthropic API does not know the model 'no-such-model'")

        def start(self, system, tools):
            return SimpleNamespace(send=lambda **kw: Reply(text="nothing to change", input_tokens=900, output_tokens=100))

    monkeypatch.setattr(provider, "AnthropicClient", FakeClaude)
    with pytest.raises(SystemExit, match="does not know the model"):
        run_cli(capsys, "toy", "--agent", "llm", "--agent-model", "no-such-model", "--run-dir", tmp_path / "bad")
    assert not (tmp_path / "bad").exists()  # refused before a run directory, or a model, was touched

    run = tmp_path / "llm"
    _, lines = run_cli(capsys, "toy", "--iters", 4, "--population", 8, "--train-batch", 32, "--report-n", 64,
                       "--agent", "llm", "--agent-every", 2, "--agent-effort", "low", "--agent-max-tokens", 9000,
                       "--agent-turn-tokens", 5000, "--agent-total-tokens", 1500, "--run-dir", run)
    assert built[-1] == {"model": "claude-fable-5-2", "effort": "low", "max_tokens": 9000}
    assert any("flatters an agent run" in line for line in lines)  # reporting on val with an agent is called out
    turns = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
             if json.loads(line)["kind"] == "agent_turn"]
    skipped = [("skipped" in t) for t in turns]  # the check before each turn spends evaluations, so turns come sooner
    # turns start while fewer than 1,500 tokens are used: the first two run (1,000 each), later ones are skipped
    assert skipped[:2] == [False, False] and all(skipped[2:])
    meta = Journal.load(run / "journal.jsonl")[0]
    assert meta["agent_model"] == "claude-fable-5-2" and meta["settings"]["agent_total_tokens"] == 1500

    # The agent's provider, model and effort may change on resume (a usage limit elsewhere): journaled and kept.
    import agentzo.agent_codex as codex

    monkeypatch.setattr(codex, "CodexClient", FakeClaude)
    switched = tmp_path / "switched"
    run_cli(capsys, "toy", "--iters", 4, "--population", 8, "--train-batch", 32, "--agent", "llm", "--agent-every", 2,
            "--agent-provider", "codex", "--agent-effort", "high", "--run-dir", switched)
    assert built[-1]["model"] == "gpt-6-astra"
    run_cli(capsys, "toy", "--resume", "--run-dir", switched, "--iters", 6, "--agent-provider", "anthropic",
            "--agent-model", "claude-opus-5-5")
    assert built[-1] == {"model": "claude-opus-5-5", "effort": "high", "max_tokens": 16000}  # effort carried over
    assert [r for r in Journal.load(switched / "journal.jsonl") if r["k"] == "settings"] == [
        {"k": "settings", "it": 4, "agent_provider": "anthropic", "agent_model": "claude-opus-5-5"}]
    run_cli(capsys, "toy", "--resume", "--run-dir", switched, "--iters", 8)  # no flags: still Claude
    assert built[-1]["model"] == "claude-opus-5-5"
    run_cli(capsys, "toy", "--resume", "--run-dir", switched, "--iters", 10, "--agent-provider", "codex")
    assert built[-1]["model"] == "gpt-6-astra"  # a provider named alone gets its own default model


def synthetic_run(path, agent, model, reports, turns, max_evals=None):
    """A run directory written by hand, so the analysis is checked against numbers chosen here."""
    path.mkdir()
    (path / "journal.jsonl").write_text(json.dumps({"k": "meta", "seed": 0, "task": "toy", "agent": agent,
                                                    "agent_model": model, "max_evals": max_evals}) + "\n")
    lines = [{"kind": "report", "split": "test", "accuracy": acc, "evals_es": es, "evals_agent": ag}
             for es, ag, acc in reports]
    lines += [{"kind": "agent_turn", "controller": "llm", **t} for t in turns]
    es, ag, _ = reports[-1]
    lines.append({"kind": "es", "it": 0, "evals_es": es, "evals_agent": ag, "peak_gib": 1.5, "over_base_gib": 0.25,
                  "score_s": 6.0, "perturb_s": 1.0, "update_s": 3.0})
    (path / "metrics.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_analyze_reads_the_numbers_it_reports(tmp_path, capsys):
    from agentzo import analyze

    synthetic_run(tmp_path / "plain", "none", None, [(0, 0, 0.10), (500, 0, 0.30), (1000, 0, 0.40)], [], max_evals=1000)
    synthetic_run(tmp_path / "llm", "llm", "claude-fable-5-2",
                  [(0, 0, 0.10), (450, 50, 0.20), (900, 90, 0.55)],
                  [{"tokens_total": 4000, "models": ["claude-fable-5-2"]},
                   {"tokens_total": 9000, "models": ["claude-fable-5-2"], "cut": True},
                   {"tokens_total": 9500, "models": ["claude-opus-4-8"]},
                   {"tokens_total": 9900, "failed": "rate limited", "models": []},
                   {"tokens_total": 9900, "skipped": "token budget for the run is used up"}], max_evals=1000)
    plain, llm = (analyze.load(tmp_path / name, "test") for name in ("plain", "llm"))
    assert llm["curve"] == [(0, 0.10), (500, 0.20), (990, 0.55)]  # the agent's evaluations are on the x-axis
    assert (llm["evals"], llm["agent_evals"], llm["agent_tokens"]) == (990, 90, 9900)
    assert llm["turns"] == {"completed": 3, "failed": 1, "cut": 1, "skipped": 1, "other model": 1}
    assert llm["overhead"] == pytest.approx(0.4) and plain["turns"]["completed"] == 0

    # Both runs were given 1,000 evaluations, so each is read at its last report within that budget.
    assert analyze.common_budget([plain, llm]) == 1000
    rows = {line.split()[0]: line.split() for line in analyze.table([plain, llm], 0.5).splitlines()}
    assert rows["run"][5] == "acc@1K" and rows["plain"][6] == "0.400" and rows["llm"][5 + 1] == "0.550"
    assert "3/1/1/1/1" in rows["llm"] and "not" in rows["plain"] and "990" in rows["llm"]
    assert analyze.accuracy_at([(0, 0.1), (100, 0.3), (200, 0.2)], 150) == 0.3
    assert analyze.evals_to_reach([(0, 0.1), (100, 0.3), (200, 0.2)], 0.25) == 100
    assert analyze.evals_to_reach([(0, 0.1)], 0.25) is None

    # Runs given different budgets are compared where the shorter one ends, and several seeds are averaged per arm.
    synthetic_run(tmp_path / "plain2", "none", None, [(0, 0, 0.10), (600, 0, 0.50)], [], max_evals=600)
    plain2 = analyze.load(tmp_path / "plain2", "test")
    assert analyze.common_budget([plain, plain2]) == 600
    arms = {line.split("  ")[0]: line.split() for line in analyze.by_arm([plain, plain2, llm], 0.5).splitlines()}
    assert arms["plain QES"][2:6] == ["2", "0.400", "0.300", "0.500"]  # at 600: 0.30 and 0.50

    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "journal.jsonl").write_text("")
    (tmp_path / "empty" / "metrics.jsonl").write_text("")
    analyze.main([str(tmp_path / "plain"), str(tmp_path / "empty")])
    assert "skipping" in capsys.readouterr().out


def test_analyze_compares_runs_at_equal_evaluations(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    from agentzo import analyze

    common = ("--population", 8, "--train-batch", 32, "--report-every", 2, "--report-split", "test", "--report-n", 128)
    run_cli(capsys, "toy", *common, "--iters", 8, "--run-dir", tmp_path / "plain")
    run_cli(capsys, "toy", *common, "--iters", 6, "--agent", "bandit", "--agent-every", 2, "--run-dir", tmp_path / "bandit")

    runs = [analyze.load(tmp_path / name, "test") for name in ("plain", "bandit")]
    assert [r["arm"] for r in runs] == ["none", "bandit"] and [r["iterations"] for r in runs] == [8, 6]
    assert [e for e, _ in runs[0]["curve"]] == [0, 512, 1024, 1536, 2048]  # one point per report, by evaluations

    analyze.main([str(tmp_path / "plain"), str(tmp_path / "bandit"), "--target", "0.99", "--plot", str(tmp_path / "a.png")])
    out = capsys.readouterr().out
    assert "acc@1.54K" in out and "not reached" in out and "block bandit" in out  # 1,536 evaluations is where the shorter run ends
    assert (tmp_path / "a.png").stat().st_size > 10_000


#### ---- checks against the real tokenizer and real data, run when they are available locally ---- ####


def _qwen_tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:
        pytest.skip("the Qwen tokenizer is not in the local Hugging Face cache")


def test_countdown_prompt_with_the_real_tokenizer(upstream, monkeypatch):
    import sys

    pytest.importorskip("pandas")
    tokenizer = _qwen_tokenizer()
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(TokensPrompt=lambda prompt_token_ids: prompt_token_ids))
    from agentzo.tasks.countdown import CountdownTask

    task = CountdownTask(tokenizer)
    example = task.examples("train")[0]
    ids = task.to_input(example)
    text = tokenizer.decode(ids)
    assert text.startswith("<|im_start|>system\nYou are a helpful assistant. You first think")
    assert f"Using the numbers {example['numbers']}, create an equation that equals {example['target']}." in text
    assert text.endswith("<|im_end|>\n<|im_start|>assistant\n") and task.to_input(example) is ids


def test_lamp_loader_on_the_real_dev_file():
    from pathlib import Path

    from agentzo.tasks.lamp import LampUserTask

    data = Path(__file__).parents[1] / "data" / "lamp_time" / "LaMP_2"
    if not (data / "dev_questions.json").exists():
        pytest.skip("no LaMP data here (scripts/fetch_lamp.sh downloads 43 MB)")
    tokenizer = _qwen_tokenizer()
    task = LampUserTask(tokenizer, data / "dev_questions.json", data / "dev_outputs.json")
    train, val, test = (task.examples(s) for s in ("train", "val", "test"))
    assert len(train) >= 28 and len(val) >= 6 and task.queries
    history, queries = test[:-len(task.queries)], test[-len(task.queries):]
    assert history and [e["id"] for e in queries] == [f"{q}/query" for q in task.queries]
    assert all(e["date"] is None for e in queries)
    dates = [e["date"] for e in train + val + history]
    assert dates == sorted(dates)
    prompt_ids, target_ids = task.to_input(train[0])
    assert tokenizer.decode(prompt_ids).endswith(train[0]["prompt"][-40:] + "<|im_end|>\n<|im_start|>assistant\n")
    assert tokenizer.decode(target_ids) == train[0]["target"] + "<|im_end|>"
    assert 0 < task.majority_baseline()["train"] <= 1


def test_a_run_is_only_replayed_or_resumed_on_the_kind_of_device_it_ran_on(tmp_path, capsys, monkeypatch):
    """Seeded CUDA noise depends on the GPU's SM count, so a journal is only exact on a matching device."""
    from agentzo.backends.toy import ToyBackend

    run = tmp_path / "run"
    run_cli(capsys, "toy", "--iters", 2, "--population", 8, "--train-batch", 32, "--report-n", 64, "--run-dir", run)
    assert Journal.load(run / "journal.jsonl")[0]["device"] == "cpu"
    run_cli(capsys, "toy", "--replay", run, "--report-n", 64)  # same device: fine

    monkeypatch.setattr(ToyBackend, "device", lambda self: "NVIDIA A100-PCIE-40GB, 94 SMs, torch 2.8.0")
    with pytest.raises(SystemExit, match=r"cannot replay .*\[cpu\].*94 SMs"):
        run_cli(capsys, "toy", "--replay", run)
    journal = run / "journal.jsonl"
    journal.write_text("\n".join(journal.read_text().splitlines()[:-2]) + "\n")  # make it look interrupted
    with pytest.raises(SystemExit, match="cannot resume"):
        run_cli(capsys, "toy", "--resume", "--run-dir", run)


def test_validation_size_is_recorded_and_old_runs_keep_200():
    from agentzo import cli

    def settings(argv, recorded):
        return cli._settings(cli._parser().parse_args(argv), recorded)

    assert settings(["countdown"], {})["val_n"] == 500  # a new run
    assert settings(["countdown", "--val-n", "300"], {})["val_n"] == 300
    old = {"agent": "none", "seed": 0}  # a journal from before the setting
    assert settings(["countdown", "--resume", "--run-dir", "x"], old)["val_n"] == 200
    assert settings(["countdown", "--resume", "--run-dir", "x"], {**old, "val_n": 500})["val_n"] == 500
    with pytest.raises(SystemExit):  # the split defines the run: it cannot change on resume
        settings(["countdown", "--resume", "--run-dir", "x", "--val-n", "500"], old)
    assert "val_n" not in settings(["toy"], {})


def test_the_agent_checks_the_whole_validation_set(monkeypatch):
    from agentzo import cli
    import agentzo.agent_anthropic as anthropic_mod

    class Fake:
        def __init__(self, model, **kwargs):
            pass

        def preflight(self):
            pass

    monkeypatch.setattr(anthropic_mod, "AnthropicClient", Fake)
    s = cli._settings(cli._parser().parse_args(["countdown", "--agent", "llm"]), {})
    assert cli._controller(s).val_check == 500
    s = cli._settings(cli._parser().parse_args(["countdown", "--agent", "llm", "--resume", "--run-dir", "x"]),
                      {"agent": "llm", "agent_model": "claude-fable-5-2"})
    assert cli._controller(s).val_check == 200


def test_runs_are_compared_on_the_test_problems_they_share(tmp_path, capsys):
    from agentzo.analyze import load_runs

    def run(name, val_n, reports):
        d = tmp_path / name
        d.mkdir()
        settings = {} if val_n is None else {"val_n": val_n}
        (d / "journal.jsonl").write_text(json.dumps({"k": "meta", "task": "countdown", "agent": "none",
                                                     "settings": settings}) + "\n")
        rows = [{"kind": "report", "split": "test", "evals_es": e, "evals_agent": 0, "accuracy": a,
                 **({"solved": s} if s else {})} for e, a, s in reports]
        (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return d

    # an old run: 1,800 test problems; its first 300 are validation problems in new runs
    old_solved = "1" * 300 + "1" * 150 + "0" * 1350  # 25% on all 1,800, 10% on the shared 1,500
    old = run("old", None, [(0, 450 / 1800, None), (50_000, 450 / 1800, old_solved)])
    new = run("new", 500, [(0, 0.2, "1" * 300 + "0" * 1200), (50_000, 0.2, "1" * 300 + "0" * 1200)])
    runs = {r["dir"]: r for r in load_runs([old, new], "test")}
    out = capsys.readouterr().out
    assert runs["old"]["curve"] == [(50_000, pytest.approx(0.1))]  # rescored; the report without results dropped
    assert runs["new"]["curve"] == [(0, 0.2), (50_000, 0.2)]  # unchanged
    assert runs["old"]["test_from"] == runs["new"]["test_from"] == 700
    assert "problems 700 on" in out and "left out" in out
    report = next(r for r in runs["old"]["lines"] if r["kind"] == "report")
    assert report["n"] == 1500 and len(report["solved"]) == 1500
    # old runs alone keep their own test set
    alone = load_runs([old], "test")[0]
    assert alone["curve"] == [(0, 0.25), (50_000, 0.25)] and alone["test_from"] == 400
