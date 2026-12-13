"""Claude through the Claude Code CLI in headless mode (`claude -p`), signed in with a Claude subscription.

A subscription authorizes Claude Code, not the API, so this provider runs one `claude -p` per request, continued
with `--resume <session>`, as agent_codex.py drives `codex exec`. Sign in once with `claude setup-token` on any
machine with a browser and pass the token it prints as CLAUDE_CODE_OAUTH_TOKEN, kept out of the repository.

Claude Code has a shell and file tools that could read the run's files, test reports included. So:
  - every built-in tool and MCP server is off (`--tools ""`, `--strict-mcp-config`), leaving only the internal
    StructuredOutput tool that returns the reply in our schema (`--json-schema`; `--disallowedTools "*"` would
    deny it too). CLAUDE.md files, skills, plugins, hooks and memory are not loaded (`--safe-mode` and
    environment variables; `--bare` would ignore a subscription sign-in). It runs in an empty temporary
    directory, with our system prompt in place of its own;
  - a request with a permission denial (an existing tool was asked for) is discarded (`AgentTurnError`). A call
    to a name that is not a tool is harmless: it is answered "No such tool", nothing runs, and the model replies
    on the next loop turn. That reply is kept, with the extra turns noted in `reasoning` (hence `--max-turns 4`);
  - the model uses the same JSON reply schema as the Codex provider for explanations, requested operations
    with their `why` fields, and closing notes. The local runtime executes the operations.
  - an API key in the environment would outrank the subscription, so it is removed for the CLI.

Usage limits. A subscription has a 5-hour and a weekly limit. A turn lost to one leaves the optimizer on its last
settings, so runs sharing a subscription would get unequal help; a limited request is therefore not a failed turn:
  - with several tokens (AGENTZO_CLAUDE_TOKEN_FILES: ":"-separated files of one token each), the request is
    retried with the next unlimited token, and the run stays on it until it is limited too;
  - when every token is limited, training waits and the request is retried every `limit_poll` seconds for up to
    AGENTZO_CLAUDE_LIMIT_WAIT_H hours (default 6, longer than the 5-hour window); then the run stops (AgentStop),
    to be resumed later. The pause is left out of the turn's time (`paused_seconds`).
    AGENTZO_CLAUDE_LIMIT_WAIT_H=0 fails the turn instead, and the run goes on.
A limited request is still written to the session's transcript, so resumed requests fork the session
(`--fork-session`) and a retry continues from the last good reply.

Run with a subscription sign-in (claude-opus-5-5, high effort); the protocol is tested with a stand-in binary.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .agent_codex import PROTOCOL as _CODEX_PROTOCOL
from .agent_codex import reply_schema
from .agent_llm import AgentStop, AgentTurnError, Reply, ToolCall, ToolResult

DEFAULT_MODEL = "claude-opus-5-5"
# Credentials that would outrank the subscription's token, and so are kept from the CLI.
OUTRANKING = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
QUIET_ENV = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
             "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1", "CLAUDE_CODE_DISABLE_WEB_FETCH": "1"}
SUBSCRIPTION = ("oauth_token", "claude.ai")  # `claude auth status` authMethod values that mean a subscription
EXPECTED_LOOP_TURNS = 2  # the StructuredOutput call, then the end of the request
# Room for a call to a tool that does not exist (answered "No such tool", after which the model sends its reply)
# without the request ending in error_max_turns.
MAX_LOOP_TURNS = 4
# a usage limit, as Claude Code reports it ("You've hit your 5-hour limit · resets 3am (America/New_York)")
USAGE_LIMIT = re.compile(r"\bhit your\b.*\blimit\b|\busage limit\b", re.IGNORECASE)
TOKEN_FILES_ENV, LIMIT_WAIT_ENV = "AGENTZO_CLAUDE_TOKEN_FILES", "AGENTZO_CLAUDE_LIMIT_WAIT_H"

PROTOCOL = _CODEX_PROTOCOL.replace(
    "Every reply you send must be a JSON object", "Every reply you send must be one JSON object, and nothing else "
    "(no code fence, no text around it),")


def _parse_reply(text: str) -> dict:
    """The JSON object in a reply; tolerates a code fence or stray text around it."""
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        return json.loads(text[start:end + 1])


class ClaudeCodeClient:
    def __init__(self, model: str = DEFAULT_MODEL, *, effort: str | None = None, max_tokens: int | None = None,
                 binary: str | None = None, timeout: float = 900.0, token_files: list[str] | None = None,
                 limit_wait_hours: float | None = None, limit_poll: float = 600.0):
        """
        model       a model the subscription can use (default Claude Opus 5.5)
        effort      low | medium | high | xhigh | max; None leaves the model's default (medium on Opus 5.5)
        max_tokens  ceiling of one reply (CLAUDE_CODE_MAX_OUTPUT_TOKENS); None leaves Claude Code's default
        binary      the claude executable (default: AGENTZO_CLAUDE_BIN, else `claude` on PATH)
        timeout     seconds one request may take before the turn is abandoned
        token_files files holding one subscription token each, used in turn as each reaches its usage limit
                    (default: AGENTZO_CLAUDE_TOKEN_FILES, ":"-separated; none: CLAUDE_CODE_OAUTH_TOKEN as set)
        limit_wait_hours  how long a request waits for a usage limit to reset when every token is limited, before
                    the run stops (default: AGENTZO_CLAUDE_LIMIT_WAIT_H, else 6); 0 fails the turn instead
        limit_poll  seconds between tries while waiting
        """
        self.model, self.effort, self.max_tokens, self.timeout = model, effort, max_tokens, timeout
        self.binary = binary or os.environ.get("AGENTZO_CLAUDE_BIN") or shutil.which("claude") or "claude"
        if token_files is None:
            token_files = [f for f in os.environ.get(TOKEN_FILES_ENV, "").split(":") if f]
        if limit_wait_hours is None:
            limit_wait_hours = float(os.environ.get(LIMIT_WAIT_ENV) or 6.0)
        self.token_files, self.limit_wait_hours, self.limit_poll = list(token_files), limit_wait_hours, limit_poll
        self.active = 0  # the token in use (an index into token_files)
        self.paused_seconds = 0.0  # time spent waiting for usage limits to reset, over the run
        self.switches = 0  # times a usage limit moved the run to another token

    def _token(self, i: int) -> str:
        try:
            token = Path(self.token_files[i]).read_text().strip()
        except OSError as e:
            raise RuntimeError(f"cannot read Claude token file {i + 1} ({self.token_files[i]}): {e}") from None
        if not token:
            raise RuntimeError(f"Claude token file {i + 1} ({self.token_files[i]}) is empty")
        return token

    def env(self) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in OUTRANKING}
        env.update(QUIET_ENV)
        if self.max_tokens:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self.max_tokens)
        if self.token_files:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = self._token(self.active)
        return env

    def preflight(self) -> None:
        """Run `claude auth status` to verify the subscription sign-in for each configured token before training."""
        for i in range(max(1, len(self.token_files))):
            self.active = i
            try:
                out = subprocess.run([self.binary, "auth", "status"], capture_output=True, text=True, timeout=60,
                                     env=self.env(), stdin=subprocess.DEVNULL)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise RuntimeError(f"could not run the Claude Code CLI ({self.binary}): {e}") from e
            try:
                method = json.loads(out.stdout).get("authMethod")
            except (ValueError, AttributeError):
                method = None
            if out.returncode != 0 or method not in SUBSCRIPTION:
                which = f" with token file {i + 1} ({self.token_files[i]})" if self.token_files else ""
                raise RuntimeError(f"Claude Code is not signed in with a subscription{which} "
                                   f"(auth status: {method or (out.stdout + out.stderr).strip()[:200]!r}). Run "
                                   "`claude setup-token` where you can open a browser and set the token it prints as "
                                   "CLAUDE_CODE_OAUTH_TOKEN for the run (or put it in a file of "
                                   f"{TOKEN_FILES_ENV}).")
        self.active = 0

    def _say(self, text: str) -> None:
        print(f"[agentzo claude-code {time.strftime('%Y-%m-%d %H:%M:%S')}] {text}", file=sys.stderr, flush=True)

    def at_limit(self, limited: set[int], detail: str, waited: float) -> float:
        """Handle a usage limit on the active token: switch to the next token not in `limited`, or wait.

        `limited` holds the tokens found limited since the last good request, the active one included. When all
        are, sleep `limit_poll` seconds and clear `limited` so all are tried again. Returns the seconds slept;
        raises AgentStop once `waited` (seconds) reaches `limit_wait_hours`."""
        n = max(1, len(self.token_files))
        spare = [i for i in ((self.active + k) % n for k in range(1, n)) if i not in limited]
        if spare:
            self._say(f"usage limit on token {self.active + 1} of {n} ({detail}); switching to token {spare[0] + 1}")
            self.active = spare[0]
            self.switches += 1
            return 0.0
        if waited >= self.limit_wait_hours * 3600:
            raise AgentStop(f"every Claude token is at its usage limit ({detail}), still after "
                            f"{waited / 3600:.1f} h of waiting; the run stops here and can be resumed")
        self._say(f"usage limit on every token ({detail}); training waits, next try in {self.limit_poll:.0f} s "
                  f"({waited / 3600:.1f} of {self.limit_wait_hours:g} h waited)")
        t = time.perf_counter()
        time.sleep(self.limit_poll)
        slept = time.perf_counter() - t
        self.paused_seconds += slept
        limited.clear()
        return slept

    def start(self, system: str, tools: list[dict]) -> "_Conversation":
        return _Conversation(self, system, tools)


class _Conversation:
    def __init__(self, owner: ClaudeCodeClient, system: str, tools: list[dict]):
        self.owner = owner
        self.session: str | None = None
        self._dir = Path(tempfile.mkdtemp(prefix="agentzo-claude-"))
        self.workdir = self._dir / "empty"  # Claude Code's working directory: nothing to read
        self.workdir.mkdir()
        listing = "\n".join(f"- {t['name']}: {t.get('description', '')} Arguments (JSON schema): "
                            f"{json.dumps(t['input_schema'])}" for t in tools)
        self.system_file = self._dir / "system.md"
        self.system_file.write_text(system + PROTOCOL.format(tools=listing))
        self.schema = json.dumps(reply_schema(tools))
        self._calls = 0

    def _command(self, message: str) -> list[str]:
        o = self.owner
        # Resumed requests do not keep tool or MCP flags, so every request passes them all again.
        cmd = [o.binary, "-p", message, "--output-format", "json", "--model", o.model,
               "--system-prompt-file", str(self.system_file), "--tools", "", "--strict-mcp-config", "--safe-mode",
               "--json-schema", self.schema, "--max-turns", str(MAX_LOOP_TURNS)]
        if o.effort:
            cmd += ["--effort", o.effort]
        if self.session:  # a fork: a request that fails (a usage limit) leaves the session it resumed untouched
            cmd += ["--resume", self.session, "--fork-session"]
        return cmd

    def _run(self, message: str) -> tuple[subprocess.CompletedProcess, dict]:
        try:
            proc = subprocess.run(self._command(message), capture_output=True, text=True, cwd=self.workdir,
                                  env=self.owner.env(), stdin=subprocess.DEVNULL, timeout=self.owner.timeout)
        except subprocess.TimeoutExpired as e:
            raise AgentTurnError(f"Claude Code did not answer within {self.owner.timeout:.0f} s") from e
        except OSError as e:
            raise AgentTurnError(f"could not run the Claude Code CLI: {e}") from e
        try:
            return proc, json.loads(proc.stdout)
        except ValueError:
            detail = (proc.stdout.strip() or proc.stderr.strip() or "no output").splitlines()[-1]
            raise AgentTurnError(f"Claude Code failed: {detail[:300]}") from None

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
        limited: set[int] = set()  # tokens found at their limit since the last good request
        waited = 0.0
        while True:
            proc, out = self._run(message)
            failed = out.get("is_error") or proc.returncode != 0 or out.get("subtype", "success") != "success"
            # usage limits ("You've hit your weekly limit · resets ..."), an expired login, max turns, ...
            detail = out.get("result") or "; ".join(map(str, out.get("errors") or [])) or out.get("subtype")
            if not (failed and USAGE_LIMIT.search(str(detail or ""))):
                break
            if self.owner.limit_wait_hours <= 0 and len(limited) + 1 >= max(1, len(self.owner.token_files)):
                break  # no waiting, and no token left to try: the turn fails
            limited.add(self.owner.active)
            waited += self.owner.at_limit(limited, str(detail)[:200], waited)
        usage = out.get("usage") or {}
        cached = int(usage.get("cache_read_input_tokens", 0) or 0)
        written = int(usage.get("cache_creation_input_tokens", 0) or 0)
        tokens_in = int(usage.get("input_tokens", 0) or 0) + cached + written
        tokens_out = int(usage.get("output_tokens", 0) or 0)
        billed = tokens_in + tokens_out
        spent = {"input": tokens_in, "cached": cached, "cache_write": written, "output": tokens_out}
        if failed:
            raise AgentTurnError(f"Claude Code failed: {str(detail)[:300]}", tokens=billed, usage=spent)
        self.session = out.get("session_id") or self.session
        if out.get("permission_denials"):  # a tool that exists was asked for: the tools are not off as intended
            raise AgentTurnError("Claude Code tried to use one of its own tools although they are off; the request "
                                 "is discarded", tokens=billed, usage=spent)
        extra = int(out.get("num_turns", 1) or 1) - EXPECTED_LOOP_TURNS
        slipped = (f"[Claude Code: {extra} extra loop turn(s), a call to a tool that does not exist; it was answered "
                   "'No such tool', nothing ran, and the reply below came after it]") if extra > 0 else ""
        text = out.get("result") or ""
        try:
            reply = out["structured_output"] if isinstance(out.get("structured_output"), dict) else _parse_reply(text)
            calls, note = reply["calls"], reply["note"]
            explanation = reply.get("explanation") or ""
            if not isinstance(calls, list) or not isinstance(note, str) or not isinstance(explanation, str):
                raise TypeError("calls must be a list, and note and explanation strings")
            tool_calls = []
            for call in calls:
                self._calls += 1
                raw = call.get("arguments", call.get("arguments_json", {}))
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw or {})
                except ValueError:
                    arguments = raw  # the runtime reports a non-object to the model
                if isinstance(arguments, dict) and call.get("why") is not None:
                    arguments = {**arguments, "why": call["why"]}
                tool_calls.append(ToolCall(f"call_{self._calls}", call["name"], arguments))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise AgentTurnError(f"Claude's reply did not follow the reply format ({type(e).__name__}: {e}): "
                                 f"{text[:200]}", tokens=billed, usage=spent) from e
        models = list((out.get("modelUsage") or {}).keys())
        return Reply(text=explanation if tool_calls else note, tool_calls=tool_calls, input_tokens=tokens_in,
                     output_tokens=tokens_out, model=models[0] if len(models) == 1 else self.owner.model,
                     closing=note if tool_calls else "", cached_tokens=cached, cache_write_tokens=written,
                     reasoning=slipped)
