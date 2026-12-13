"""Train a 4-bit model with forward passes only (QES) on a simulated phone, optionally steered by an agent.

    python -m agentzo toy                                   CPU demo, no downloads
    python -m agentzo countdown --model <GPTQ-INT4 id>      GPU (vLLM), Countdown
    python -m agentzo lamp --lamp-questions <file> ...      GPU (vLLM), one LaMP user

  --iters 0            only measure the base model
  --agent NAME         who steers the optimizer: none (plain QES), cosine, bandit, llm
  --agent-provider P   for --agent llm: anthropic (Claude API, default), claude-code (Claude subscription, headless
                       Claude Code), openai (API key) or codex (ChatGPT sign-in)
  --max-evals N        the run's evaluation budget; give every arm of a comparison the same N
  --resume             continue the run in --run-dir after an interruption, as it was started
  --replay RUN_DIR     rebuild a trained model from the base checkpoint and its journal, and verify it
"""
from __future__ import annotations

import argparse
import os
import json
from dataclasses import replace
from pathlib import Path

from .journal import Journal, replay
from .loop import train
from .runtime import GIB, ESConfig, MemoryBudget, Runtime, check_device
from .upstream import QES_COMMIT

DEFAULTS = {
    "seed": 0, "agent": "none", "agent_every": 10, "agent_provider": "anthropic", "agent_turn_tokens": 30_000,
    "agent_max_tokens": 16_000, "budget_gb": 5.0, "headroom_gb": 1.5, "toy_seed": 0,
    "model": "Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4", "max_tokens": 1024, "lamp_task": "LaMP_2",
    "report_every": 0, "report_split": "val",
}
# What may differ when a run is continued; everything else defines the run and comes from its journal. The agent's
# provider and model may change (e.g. after a usage limit ends one early): every turn's record names the model
# that answered it, so an analysis can split the run there.
AGENT_CLIENT = ("agent_provider", "agent_model", "agent_effort")
CHANGEABLE_ON_RESUME = ("iters", "max_evals", "report_every", "report_split", "report_n", "agent_every",
                        "agent_total_tokens", *AGENT_CLIENT)
# Of those, the ones a resume records in the journal (a `settings` record), so a later resume keeps them.
RECORDED_ON_RESUME = ("agent_every", "agent_total_tokens", *AGENT_CLIENT)
# Default --agent-model per provider.
AGENT_MODELS = {"anthropic": "claude-fable-5-2", "claude-code": "claude-opus-5-5", "openai": "gpt-6-astra",
                "codex": "gpt-6-astra"}
OPTIMIZER = ("sigma", "alpha", "population", "train_batch", "streams", "phase")


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)  # no defaults here: an unset flag must be recognisable
    common.add_argument("--iters", type=int, help="total ES iterations for the run")
    common.add_argument("--max-evals", type=int, help="evaluation budget, optimizer and agent together "
                        "(test reports are not charged)")
    common.add_argument("--seed", type=int, help="seed of the optimizer's noise and batches (default 0)")
    common.add_argument("--population", type=int)
    common.add_argument("--sigma", type=float)
    common.add_argument("--alpha", type=float)
    common.add_argument("--active", nargs="+", metavar="GLOB", help="parameter groups to train "
                        "(default: all, or the checkpoint's azo_quant.json `active`)")
    common.add_argument("--train-batch", type=int, help="train examples per population member (default: all)")
    common.add_argument("--streams", choices=["shared", "per_group"])
    common.add_argument("--phase", choices=["uniform", "zero"],
                        help="residual phase of the first update (the original QES implementation uses uniform, "
                             "zero removes the initial kick)")
    common.add_argument("--budget-gb", type=float, help="peak memory budget of the simulated phone in GiB (default 5)")
    common.add_argument("--run-dir", type=Path, help="where to write journal.jsonl and metrics.jsonl")
    common.add_argument("--overwrite", action="store_true", help="replace a run that already exists in --run-dir")
    common.add_argument("--resume", action="store_true", help="continue the run in --run-dir")
    common.add_argument("--report-every", type=int,
                        help="measure every this many iterations' worth of evaluations (default: never)")
    common.add_argument("--report-split", choices=["train", "val", "test"],
                        help="default val; use test for numbers that get reported")
    common.add_argument("--report-n", type=int)
    common.add_argument("--replay", type=Path, metavar="RUN_DIR",
                        help="rebuild the model from RUN_DIR/journal.jsonl instead of training")

    agent = common.add_argument_group("agent")
    agent.add_argument("--agent", choices=["none", "cosine", "bandit", "llm"],
                       help="none: plain QES. cosine: sigma schedule. bandit: part of the network at a time. llm: the LLM agent")
    agent.add_argument("--agent-every", type=int,
                       help="iterations' worth of evaluations between agent turns (default 10)")
    agent.add_argument("--agent-provider", choices=sorted(AGENT_MODELS),
                       help="whose model is the agent for --agent llm (default anthropic)")
    agent.add_argument("--agent-model",
                       help="model id for --agent llm (default: claude-fable-5-2 for anthropic, claude-opus-5-5 for "
                            "claude-code, gpt-6-astra for openai and codex)")
    agent.add_argument("--agent-effort", choices=["low", "medium", "high", "xhigh", "max"])
    agent.add_argument("--agent-turn-tokens", type=int, help="token budget of one agent turn (default 30000)")
    agent.add_argument("--agent-total-tokens", type=int,
                       help="token budget of the agent over the whole run (default and 0: no limit)")
    agent.add_argument("--agent-max-tokens", type=int, help="ceiling of one model reply (default 16000)")
    agent.add_argument("--agent-decisions", type=int,
                       help="turns that may commit a change over the run (default: no limit); the agent is consulted "
                            "every turn and chooses where to spend them")
    agent.add_argument("--agent-goal", help="the goal sentence in the agent's prompt (default: built from the model "
                                            "and task names)")
    agent.add_argument("--agent-task-facts", help="facts about the task for the agent's prompt (default: none)")

    parser = argparse.ArgumentParser(prog="agentzo", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="task", required=True)
    toy = sub.add_parser("toy", parents=[common], help="tiny 4-bit MLP on the CPU")
    toy.add_argument("--toy-seed", type=int, help="seed of the toy model and its data (default 0)")

    gpu = argparse.ArgumentParser(add_help=False)
    gpu.add_argument("--model", help="a GPTQ-INT4 checkpoint or a mixed-bit directory with azo_quant.json "
                     "(default Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4)")
    gpu.add_argument("--headroom-gb", type=float,
                     help="part of the budget kept free of vLLM for the optimizer's own allocations, in GiB (default 1.5)")
    gpu.add_argument("--max-seqs", type=int,
                     help="sequences vLLM processes at once (default: vLLM's, 256 on an A100). Its default of "
                          "1,024 on larger non-A100 GPUs does not fit a 5 GiB budget. Pass 256 there")
    countdown = sub.add_parser("countdown", parents=[common, gpu], help="Countdown on a GPTQ-INT4 model")
    countdown.add_argument("--max-tokens", type=int, help="generation limit per answer (default 1024)")
    countdown.add_argument("--val-n", type=int,
                           help="validation problems (default 500, the problems after the 200 training ones); the "
                                "rest are the test set. The LLM agent's model is scored on all of them before every "
                                "turn. A resumed run whose journal records no --val-n uses 200")
    lamp = sub.add_parser("lamp", parents=[common, gpu], help="personalize a GPTQ-INT4 model to one LaMP user")
    lamp.add_argument("--lamp-questions", help="a LaMP *_questions.json (see scripts/fetch_lamp.sh)")
    lamp.add_argument("--lamp-outputs", help="the matching *_outputs.json, for the user's held-out query")
    lamp.add_argument("--lamp-task", choices=["LaMP_2", "LaMP_4"])
    lamp.add_argument("--lamp-user", help="id of the entry to personalize to (default: the longest history)")
    return parser


def _settings(args, recorded: dict) -> dict:
    """Every setting of the run: what was given, else what the journal recorded, else the default."""
    given = {k: v for k, v in vars(args).items() if k not in ("task", "run_dir", "overwrite", "resume", "replay")}
    if given.get("active") is not None:
        given["active"] = list(given["active"])
    if args.resume:
        clash = sorted(k for k, v in given.items()
                       if v is not None and k not in CHANGEABLE_ON_RESUME and v != recorded.get(k))
        if clash:
            raise SystemExit("--resume continues the run as it was started, but these flags differ from its journal: "
                             + ", ".join(f"--{k.replace('_', '-')}" for k in clash)
                             + ". Drop them, or start a new run directory.")
    s = {k: v if v is not None else recorded.get(k, DEFAULTS.get(k)) for k, v in given.items()}
    if given.get("agent_provider") not in (None, recorded.get("agent_provider")) and given.get("agent_model") is None:
        s["agent_model"] = None  # Use the new provider's default model when --agent-model is omitted.
    if s["agent_model"] is None:  # neither given nor recorded: the provider's default
        s["agent_model"] = AGENT_MODELS[s["agent_provider"]]
    if "val_n" in s and s["val_n"] is None:  # Countdown: a recorded run without the setting had 200
        from .tasks.countdown import N_VAL, N_VAL_BEFORE
        s["val_n"] = N_VAL_BEFORE if recorded else N_VAL
    return s


def _controller(s: dict):
    if s["agent"] == "none":
        return None
    if s["agent"] == "cosine":
        from .controllers import CosineSigma
        return CosineSigma()
    if s["agent"] == "bandit":
        from .controllers import BlockBandit
        return BlockBandit()
    provider = s["agent_provider"]
    try:
        from .agent_llm import LLMAgent
        if provider == "openai":
            from .agent_openai import OpenAIClient as Client
        elif provider == "codex":
            from .agent_codex import CodexClient as Client
        elif provider == "claude-code":
            from .agent_claude_code import ClaudeCodeClient as Client
        else:
            from .agent_anthropic import AnthropicClient as Client
        client = Client(s["agent_model"], effort=s["agent_effort"], max_tokens=s["agent_max_tokens"])
        client.preflight()  # before the model is loaded: a missing key should not cost a GPU start-up
    except ImportError:
        raise SystemExit(f"--agent llm --agent-provider {provider} needs the {provider} package: pip install {provider}")
    except RuntimeError as e:
        raise SystemExit(f"--agent llm: {e}")
    # A failed turn (network, bad reply) never stops the run: the optimizer keeps the last settings and the next turn
    # tries again. A Claude Code usage limit is not a failed turn: the provider switches token or waits for the
    # reset, and stops the run (AgentStop) only past its wait (agent_claude_code.py).
    return LLMAgent(client, turn_tokens=s["agent_turn_tokens"], total_tokens=s["agent_total_tokens"] or None,
                    max_failed_turns=None,
                    decisions=s.get("agent_decisions"), goal=s.get("agent_goal"), task_facts=s.get("agent_task_facts"),
                    # the whole validation set, so the agent judges by the least noisy check there is
                    **({"val_check": s["val_n"]} if s.get("val_n") else {}))


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.resume and not args.run_dir:
        raise SystemExit("--resume needs --run-dir")
    source = args.replay or (args.run_dir if args.resume else None)
    try:
        # Read only: a journal is repaired (a cut-off last line dropped) by the runtime, once it holds the run's lock.
        records = Journal.load(source / "journal.jsonl", tolerate_cut_tail=args.resume) if source else None
    except FileNotFoundError:
        raise SystemExit(f"no journal in {source}")
    except ValueError:
        raise SystemExit(f"{source / 'journal.jsonl'} is damaged; --resume can repair a cut-off last line")
    described = next((r for r in records or [] if r["k"] == "meta"), {})
    if described and described.get("task") != args.task:
        raise SystemExit(f"{source} is a {described.get('task')!r} run, not {args.task!r}")
    recorded = dict(described.get("settings", {}))
    for r in records or []:
        if r["k"] == "settings":  # agent settings changed by an earlier resume
            recorded.update({k: v for k, v in r.items() if k not in ("k", "it")})
    s = _settings(args, recorded)
    budget = MemoryBudget(limit_bytes=int(s["budget_gb"] * GIB))
    controller = None if args.replay else _controller(s)

    if args.task == "toy":
        from .backends.toy import TOY_CONFIG, make_toy

        backend, task = make_toy(s["toy_seed"])
        base_cfg, default_iters = TOY_CONFIG, 40
    else:
        from .backends.vllm_int4 import VLLMInt4Backend

        # A mixed-bit checkpoint (built by quant/): a bf16 model dir whose azo_quant.json names its codes and may
        # suggest a search (active groups, per-group sigma/alpha multipliers).
        spec_path = Path(s["model"] or "") / "azo_quant.json"
        spec = json.loads(spec_path.read_text()) if s["model"] and spec_path.exists() else None
        extension = {}
        if spec:
            os.environ["AZO_MIXED_QUANT"] = spec["quant"]
            extension = {"worker_extension_cls": "agentzo.backends.vllm_mixed.AzoMixedWorkerExtension"}
        backend = VLLMInt4Backend(s["model"], budget_bytes=budget.limit_bytes,
                                  es_headroom_bytes=int(s["headroom_gb"] * GIB), max_tokens=s.get("max_tokens") or 1024,
                                  max_num_seqs=s["max_seqs"], **extension)
        base_cfg = ESConfig()  # original QES settings for the 1.5B INT4 model on Countdown
        if spec:
            base_cfg = replace(base_cfg, active=tuple(spec.get("active") or ("*",)), scale=tuple(spec.get("scale") or ()))
        if args.task == "countdown":
            from .tasks.countdown import CountdownTask

            try:
                task, default_iters = CountdownTask(backend.tokenizer, n_val=s["val_n"]), 300
            except ValueError as e:
                raise SystemExit(f"--val-n: {e}")
        else:
            from .tasks.lamp import LampUserTask

            if not s["lamp_questions"]:
                raise SystemExit("lamp needs --lamp-questions")
            task = LampUserTask(backend.tokenizer, s["lamp_questions"], s["lamp_outputs"],
                                task=s["lamp_task"], user=s["lamp_user"])
            s["lamp_user"], default_iters = task.user, 100
            print("majority", json.dumps(task.majority_baseline()))
    iters = default_iters if s["iters"] is None else s["iters"]
    reporting = (s["report_split"], s["report_n"])

    if args.replay:
        try:
            check_device(described.get("device"), backend.device(), f"cannot replay {args.replay}")
        except ValueError as e:
            raise SystemExit(str(e))
        rt = Runtime(backend, task, budget=budget)
        print("base    ", json.dumps(rt.report(*reporting)))
        result = replay(records, backend.engine)
        if not result["verified"]:
            raise SystemExit(f"{args.replay}: the journal has no fingerprints, so nothing could be verified")
        print(f"replayed {result['iterations']} iteration(s), {result['verified']} fingerprint(s) verified")
        if not result["ended"]:
            print(f"WARNING: no end record. That run did not finish; these are its weights after "
                  f"{result['iterations']} iteration(s).")
        print("replayed", json.dumps(rt.report(*reporting, fresh=True)))  # the replay changed the weights
        return

    try:
        if args.resume:
            rt = Runtime(backend, task, budget=budget, run_dir=args.run_dir, resume=True, max_evals=args.max_evals)
            print(f"resumed  at iteration {rt.it} with {rt.spent()} evaluations spent")
            changed = {k: s[k] for k in RECORDED_ON_RESUME if s.get(k) != recorded.get(k)}
            if changed:
                rt.journal.append({"k": "settings", "it": rt.it, **changed})
                print("settings", json.dumps(changed))
        else:
            overrides = {k: s[k] for k in OPTIMIZER if s[k] is not None}
            if s["active"]:
                overrides["active"] = tuple(s["active"])
            meta = {"task": args.task, "agent": s["agent"], "settings": {**s, "iters": iters},
                    "agent_model": s["agent_model"] if s["agent"] == "llm" else None,
                    "agent_provider": s["agent_provider"] if s["agent"] == "llm" else None,
                    "model": None if args.task == "toy" else s["model"],
                    "upstream_qes": None if args.task == "toy" else QES_COMMIT}
            if args.task == "lamp":
                meta["majority_baseline"] = task.majority_baseline()
            rt = Runtime(backend, task, replace(base_cfg, **overrides), seed=s["seed"], budget=budget,
                         run_dir=args.run_dir, overwrite=args.overwrite, meta=meta, max_evals=s["max_evals"])
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    if rt.it == 0:
        print("base    ", json.dumps(rt.report(*reporting)))  # also for a run interrupted before its first step
    train(rt, iters, controller, agent_every=s["agent_every"], report_every=s["report_every"],
          report_split=s["report_split"], report_n=s["report_n"], final_report=bool(iters))
    if iters:
        print("trained ", json.dumps(rt.report(*reporting)))  # the final report train() just made


if __name__ == "__main__":
    main()
