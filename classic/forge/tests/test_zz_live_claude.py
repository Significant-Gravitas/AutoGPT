"""Temporary check for #18584 + #18611 + #18180, never merged.

Runs the real Classic agent on Claude 5 through a relay that notes how each call went.
Prints strategy names, model names, counts and errors only.
"""

import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

pytestmark = pytest.mark.skipif(
    not os.getenv("ANTHROPIC_AUTH_TOKEN"), reason="needs ANTHROPIC_AUTH_TOKEN"
)
UPSTREAM = os.getenv("LIVE_UPSTREAM", "https://api.anthropic.com")
WORKERS = int(os.getenv("LIVE_WORKERS", "7"))
BIN = Path(sys.executable).parent
SMART, FAST = "claude-sonnet-5-6", "claude-haiku-5-5"
STRATEGIES = [
    "one_shot",
    "plan_execute",
    "rewoo",
    "reflexion",
    "tree_of_thoughts",
    "lats",
    "multi_agent_debate",
]
TASK = (
    "Read the file called file_to_read.txt and write its content to a file "
    "called output.txt"
)


class Relay:
    """Passes requests on to Anthropic and keeps a line about each."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        relay = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def forward(self, body=None):
                keep = ("authorization", "content-type", "x-api-key")
                r = requests.request(
                    self.command,
                    UPSTREAM + self.path,
                    data=body,
                    headers={
                        k: v
                        for k, v in self.headers.items()
                        if k.lower() in keep or k.lower().startswith("anthropic-")
                    },
                    timeout=170,
                )
                if body and self.path.startswith("/v1/messages"):
                    relay.note(json.loads(body), r)
                self.send_response(r.status_code)
                self.send_header(
                    "content-type", r.headers.get("content-type", "application/json")
                )
                self.send_header("content-length", str(len(r.content)))
                self.end_headers()
                self.wfile.write(r.content)

            def do_GET(self):
                self.forward()

            def do_POST(self):
                self.forward(self.rfile.read(int(self.headers["content-length"])))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def note(self, req: dict, r: requests.Response) -> None:
        res = r.json()
        blocks, usage = res.get("content") or [], res.get("usage") or {}
        self.calls.append(
            {
                "model": req["model"],
                "status": r.status_code,
                "tools": len(req.get("tools") or []),
                "effort": (req.get("output_config") or {}).get("effort", "unset"),
                "kinds": [b["type"] for b in blocks],
                "text": any(b["type"] == "text" and b["text"] for b in blocks),
                "thought": any(b.get("thinking") for b in blocks),
                "used": [b["name"] for b in blocks if b["type"] == "tool_use"],
                "in": usage.get("input_tokens"),
                "out": usage.get("output_tokens"),
                "end": res.get("stop_reason"),
                "error": (res.get("error") or {}).get("message", "")[:300],
            }
        )

    def lines(self) -> list[str]:
        return [
            f"{c['model']:17} {c['status']} tools={c['tools']} effort={c['effort']} "
            f"in={c['in']} out={c['out']} {c['end']} {c['kinds']} used={c['used']} "
            f"{c['error']}"
            for c in self.calls
        ]


def environment(relay: Relay, **extra: str) -> dict[str, str]:
    drop = ("OPENAI", "SMART_LLM", "FAST_LLM", "REASONING")
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    env.update(ANTHROPIC_API_BASE_URL=relay.url, NONINTERACTIVE_MODE="true", **extra)
    return env


def show(capsys, title: str, lines: list[str]) -> None:
    with capsys.disabled():
        print(f"\nLIVE {title}")
        for line in lines:
            for part in line.splitlines():
                print(f"LIVE   {part}")


def attempt(job: tuple[str, Path]) -> dict:
    strategy, folder = job
    relay = Relay()
    folder.mkdir()
    (folder / "file_to_read.txt").write_text("Hello World!")
    try:
        run = subprocess.run(
            [str(BIN / "autogpt"), "run", "--continuous", "--continuous-limit", "10"]
            + ["--skip-reprompt", "--skip-news"],
            input=TASK + "\n" + "\n" * 5,
            cwd=folder,
            env=environment(
                relay, PROMPT_STRATEGY=strategy, SMART_LLM=SMART, FAST_LLM=FAST
            ),
            capture_output=True,
            text=True,
            timeout=280,
        )
        said, code = run.stdout + run.stderr, str(run.returncode)
    except subprocess.TimeoutExpired as e:
        said, code = str(e.stdout) + str(e.stderr), "timed out"
    relay.server.shutdown()
    said = re.sub(r"\x1b\[[0-9;]*m", "", said)
    out = folder / "output.txt"
    wrote = out.exists() and out.read_text().strip() == "Hello World!"
    finished = "Agent finished" in said
    errors = [x.strip() for x in said.splitlines() if re.search(r"\w+Error\b", x)]
    with_tools = [c for c in relay.calls if c["tools"]]
    return {
        "works": wrote and finished,
        "line": f"{'WORKS' if wrote and finished else 'FAILS'}  {strategy:19} "
        f"wrote={wrote} finished={finished} exit={code} calls={len(relay.calls)} "
        f"with_tools={len(with_tools)} "
        f"no_text={sum(not c['text'] for c in with_tools)} "
        f"readable_thinking={sum(c['thought'] for c in relay.calls)} "
        f"bad={[(c['status'], c['error']) for c in relay.calls if c['status'] != 200]} "
        f"models={sorted({c['model'] for c in relay.calls})} "
        f"retries={said.count('Parsing attempt #')} "
        f"denied={said.count('Permission denied')} "
        f"used={[n for c in relay.calls for n in c['used']]}"
        + (f"\n  last error: {errors[-1][:230]}" if errors else ""),
    }


def test_every_strategy(tmp_path, capsys):
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(attempt, [(s, tmp_path / s) for s in STRATEGIES]))
    show(capsys, "autogpt run", [r["line"] for r in results])
    assert all(r["works"] for r in results)


def test_tree_of_thoughts_on_gpt_6(tmp_path, capsys):
    (tmp_path / "file_to_read.txt").write_text("Hello World!")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}
    env.update(NONINTERACTIVE_MODE="true", PROMPT_STRATEGY="tree_of_thoughts")
    env.update(SMART_LLM="gpt-6.2-sol", FAST_LLM="gpt-6-luna")
    run = subprocess.run(
        [str(BIN / "autogpt"), "run", "--continuous", "--continuous-limit", "10"]
        + ["--skip-reprompt", "--skip-news"],
        input=TASK + "\n" + "\n" * 5,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=280,
    )
    out = tmp_path / "output.txt"
    wrote = out.exists() and out.read_text().strip() == "Hello World!"
    finished = "Agent finished" in run.stdout + run.stderr
    show(capsys, "gpt-6.2-sol", [f"tree_of_thoughts wrote={wrote} finished={finished}"])
    assert wrote and finished
