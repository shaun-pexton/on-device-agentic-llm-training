"""OpenAI models through the Codex CLI, signed in with a ChatGPT account (`codex login --device-auth`).

A ChatGPT sign-in authorizes the Codex CLI, not the OpenAI API, so this provider drives `codex exec`: one
`codex exec` per request, continued with `codex exec resume <thread>`.

Codex is a coding agent with a shell, which on the training machine could read the run's files, test-set reports
included. So:
  - its tools are disabled (`shell_tool`, browser, computer use, apps, plugins, web search, ...), it runs
    read-only in an empty temporary directory, and our instructions replace its built-in ones;
  - any turn in which Codex still ran a tool is discarded (`AgentTurnError`);
  - our tools (the five operations and notes) are not Codex tools: the model replies with JSON matching a
    schema (`--output-schema`), either an explanation and a list of calls, each with its `why`, or its closing
    note, and we run the calls.
    Codex's reasoning summaries are kept with the reply for the record.

Run with a ChatGPT sign-in (gpt-6-astra, high effort); the protocol is tested with a stand-in binary.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .agent_llm import AgentTurnError, Reply, ToolCall, ToolResult

DEFAULT_MODEL = "gpt-6-astra"
# Codex features that give the model a tool or load outside content. Disabled for every request.
DISABLED_FEATURES = ("shell_tool", "shell_snapshot", "code_mode_host", "image_generation", "in_app_browser",
                     "browser_use", "browser_use_external", "computer_use", "apps", "plugins", "remote_plugin",
                     "skill_search", "skill_mcp_dependency_install", "sleep_tool", "tool_suggest")
# Items a reply may contain. Anything else (command_execution, file_change, mcp_tool_call, web_search, ...)
# means Codex acted on its own, and the turn is discarded.
ALLOWED_ITEMS = {"agent_message", "reasoning", "error", "todo_list"}

PROTOCOL = """

How to call your tools
You cannot call tools directly. Every reply you send must be a JSON object with three keys, \
`explanation`, `calls` and `note`. To use tools, write in `explanation` what you will do now and why, and \
what outcome would confirm or refute your current hypothesis; put the calls in `calls`, each as \
{{"name": <tool>, "arguments_json": <the tool's arguments as a JSON object, encoded as a string, without \
`why`>, "why": <one sentence on what this call should show or change>}}; and leave `note` empty. They run \
in order, and the next message gives you their results in the same order. To end your turn, reply with an \
empty `calls` list, your note to yourself in `note`, and `explanation` empty; or, if your last calls only write \
notes, put them in `calls` and your note in `note` in the same reply, which ends the turn without another \
message. The tools and their arguments:
{tools}"""


def reply_schema(tools: list[dict]) -> dict:
    return {
        "type": "object",
        "properties": {
            "calls": {"type": "array", "items": {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": [t["name"] for t in tools]},
                               "arguments_json": {"type": "string"}, "why": {"type": "string"}},
                "required": ["name", "arguments_json", "why"], "additionalProperties": False}},
            "explanation": {"type": "string"},
            "note": {"type": "string"},
        },
        "required": ["explanation", "calls", "note"], "additionalProperties": False,
    }


class CodexClient:
    def __init__(self, model: str = DEFAULT_MODEL, *, effort: str | None = None, max_tokens: int | None = None,
                 binary: str | None = None, codex_home: str | None = None, timeout: float = 900.0):
        """
        model       a model the Codex sign-in can use
        effort      reasoning effort (`model_reasoning_effort`); None leaves Codex's default
        max_tokens  accepted for interface parity and ignored: Codex sets its own reply limit
        binary      the codex executable (default: AGENTZO_CODEX_BIN, else `codex` on PATH)
        codex_home  the Codex home holding the sign-in (default: CODEX_HOME, else Codex's own default)
        timeout     seconds one request may take before the turn is abandoned
        """
        self.model, self.effort, self.timeout = model, effort, timeout
        self.binary = binary or os.environ.get("AGENTZO_CODEX_BIN") or shutil.which("codex") or "codex"
        self.codex_home = codex_home or os.environ.get("CODEX_HOME")

    def env(self) -> dict:
        return dict(os.environ, **({"CODEX_HOME": self.codex_home} if self.codex_home else {}))

    def preflight(self) -> None:
        """Run `codex login status` to check the CLI sign-in before training."""
        try:
            out = subprocess.run([self.binary, "login", "status"], capture_output=True, text=True, timeout=60,
                                 env=self.env(), stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"could not run the Codex CLI ({self.binary}): {e}") from e
        status = (out.stdout + out.stderr).lower()
        if out.returncode != 0 or "logged in" not in status or "not logged in" in status:
            raise RuntimeError("Codex is not signed in: run `codex login --device-auth` "
                               f"(with CODEX_HOME={self.codex_home or '~/.codex'})")

    def start(self, system: str, tools: list[dict]) -> "_Conversation":
        return _Conversation(self, system, tools)


class _Conversation:
    def __init__(self, owner: CodexClient, system: str, tools: list[dict]):
        self.owner = owner
        self.thread: str | None = None
        self._dir = Path(tempfile.mkdtemp(prefix="agentzo-codex-"))
        self.workdir = self._dir / "empty"  # Codex's working directory: nothing to read
        self.workdir.mkdir()
        listing = "\n".join(f"- {t['name']}: {t.get('description', '')} Arguments (JSON schema): "
                            f"{json.dumps(t['input_schema'])}" for t in tools)
        self.instructions = self._dir / "instructions.md"
        self.instructions.write_text(system + PROTOCOL.format(tools=listing))
        self.schema = self._dir / "reply_schema.json"
        self.schema.write_text(json.dumps(reply_schema(tools)))
        self._calls = 0

    def _command(self, message: str) -> list[str]:
        o = self.owner
        cmd = [o.binary, "exec"] + (["resume", self.thread] if self.thread else [])
        cmd += ["--json", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
                "--output-schema", str(self.schema), "-m", o.model,
                "-c", 'sandbox_mode="read-only"', "-c", 'web_search="disabled"',
                "-c", f"model_instructions_file={json.dumps(str(self.instructions))}"]
        if o.effort:
            cmd += ["-c", f"model_reasoning_effort={json.dumps(o.effort)}"]
        # Kept in the transcript. With gpt-6-astra these are only section headings ("Checking puzzle solvability"),
        # so the model's reasons come from its `explanation` and each call's `why`.
        cmd += ["-c", 'model_reasoning_summary="detailed"']
        for feature in DISABLED_FEATURES:
            cmd += ["--disable", feature]
        return cmd + [message]

    def send(self, *, user: str | None = None, tool_results: list[ToolResult] | None = None) -> Reply:
        if user is not None:
            message = user
        else:
            results = []
            for r in tool_results or []:
                try:
                    content = json.loads(r.content)
                except ValueError:
                    content = r.content
                results.append({"call": r.id, "result": content})
            message = "Results of your calls, in order:\n" + json.dumps(results)
        try:
            proc = subprocess.run(self._command(message), capture_output=True, text=True, cwd=self.workdir,
                                  env=self.owner.env(), stdin=subprocess.DEVNULL, timeout=self.owner.timeout)
        except subprocess.TimeoutExpired as e:
            raise AgentTurnError(f"Codex did not answer within {self.owner.timeout:.0f} s") from e
        except OSError as e:
            raise AgentTurnError(f"could not run the Codex CLI: {e}") from e

        texts, reasoning, tokens_in, tokens_out, failure, acted = [], [], 0, 0, None, None
        cached = 0
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "thread.started":
                self.thread = self.thread or event.get("thread_id")
            elif kind == "item.completed":
                item = event.get("item", {})
                if item.get("type") == "agent_message":
                    texts.append(item.get("text", ""))
                elif item.get("type") == "reasoning" and item.get("text"):
                    reasoning.append(item["text"])
                elif item.get("type") not in ALLOWED_ITEMS:
                    acted = item.get("type")
            elif kind == "turn.completed":
                usage = event.get("usage") or {}
                tokens_in += int(usage.get("input_tokens", 0))  # cached input included
                cached += int(usage.get("cached_input_tokens", 0))
                tokens_out += int(usage.get("output_tokens", 0)) + int(usage.get("reasoning_output_tokens", 0))
            elif kind in ("turn.failed", "error"):
                error = event.get("error") or {}
                failure = error.get("message") if isinstance(error, dict) else str(error)
                failure = failure or event.get("message") or json.dumps(event)[:300]
        billed = tokens_in + tokens_out
        if acted:
            raise AgentTurnError(f"Codex used one of its own tools ({acted}) although they are disabled; the turn "
                                 "is discarded", tokens=billed)
        if failure or proc.returncode != 0:
            detail = failure or (proc.stderr.strip().splitlines() or ["no output"])[-1]
            raise AgentTurnError(f"Codex failed: {detail[:300]}", tokens=billed)
        if not texts:
            raise AgentTurnError("Codex returned no reply", tokens=billed)
        try:
            reply = json.loads(texts[-1])
            calls = reply["calls"]
            note = reply["note"]
            explanation = reply.get("explanation") or ""  # required by the schema; a reply without one still runs
            if not isinstance(calls, list) or not isinstance(note, str) or not isinstance(explanation, str):
                raise TypeError("calls must be a list, and note and explanation strings")
            tool_calls = []
            for call in calls:
                self._calls += 1
                try:
                    arguments = json.loads(call["arguments_json"]) if call["arguments_json"].strip() else {}
                except ValueError:
                    arguments = call["arguments_json"]  # the runtime reports a non-object to the model
                if isinstance(arguments, dict) and call.get("why") is not None:
                    arguments = {**arguments, "why": call["why"]}
                tool_calls.append(ToolCall(f"call_{self._calls}", call["name"], arguments))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise AgentTurnError(f"Codex's reply did not follow the reply format ({type(e).__name__}: {e}): "
                                 f"{texts[-1][:200]}", tokens=billed) from e
        return Reply(text=explanation if tool_calls else note, tool_calls=tool_calls, input_tokens=tokens_in,
                     output_tokens=tokens_out, model=self.owner.model, reasoning="\n\n".join(reasoning),
                     closing=note if tool_calls else "", cached_tokens=cached)
