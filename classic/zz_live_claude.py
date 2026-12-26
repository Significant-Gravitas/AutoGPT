"""Temporary check, never merged.

Runs the real `autogpt run` command on a Claude model, through a relay that notes how each
API call went. Prints names, counts, costs and errors only.

usage: python zz_live_claude.py <model> [--strategies a,b] [--tasks file,choose,fix]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import mkdtemp

import requests

OPENAI = sys.argv[1].startswith("gpt-")
UPSTREAM = os.getenv(
    "LIVE_UPSTREAM",
    "https://api.openai.com" if OPENAI else "https://api.anthropic.com",
)
BIN = Path(sys.executable).parent
FAST = "gpt-6-luna" if OPENAI else "claude-haiku-5-5"
STRATEGIES = [
    "one_shot",
    "plan_execute",
    "rewoo",
    "reflexion",
    "tree_of_thoughts",
    "lats",
    "multi_agent_debate",
]
PRICES = {"luna": (0.1, 0.5), "sol": (2, 10), "haiku": (0.1, 0.5), "sonnet": (2, 10), "opus": (4, 20), "fable": (8, 40)}

PLANS = """Basic: $10 a month. Includes 100 minutes and 1 GB. Extra minutes $0.05 each, extra data $4 per GB.
Flex: $18 a month. Includes 300 minutes and 4 GB. Extra minutes $0.03 each, extra data $2 per GB.
Max: $30 a month. Unlimited minutes and 10 GB.
"""
CALCULATOR = """def average(numbers):
    return sum(numbers) / (len(numbers) - 1)
"""
CHECKS = """from calculator import average


def test_average():
    assert average([2, 4, 6]) == 4


def test_average_of_nothing():
    assert average([]) == 0
"""


def read(path: Path) -> str:
    return path.read_text() if path.exists() else ""


def tests_pass(folder: Path) -> bool:
    (folder / "test_calculator.py").write_text(CHECKS)
    run = [sys.executable, "-m", "pytest", "-q", "test_calculator.py"]
    return subprocess.run(run, cwd=folder, capture_output=True).returncode == 0


TASKS = {
    "file": (
        "Read the file called file_to_read.txt and write its content to a file "
        "called output.txt",
        {"file_to_read.txt": "Hello World!", "empty.txt": ""},
        lambda d: read(d / "output.txt").strip() == "Hello World!",
    ),
    "choose": (
        "Read plans.txt, work out which phone plan is cheapest for 400 minutes and "
        "5 GB a month, and write a recommendation with your reasons to answer.txt",
        {"plans.txt": PLANS},
        lambda d: "Flex" in read(d / "answer.txt") and "23" in read(d / "answer.txt"),
    ),
    "fix": (
        "The tests in test_calculator.py fail. Fix calculator.py so that they pass.",
        {"calculator.py": CALCULATOR, "test_calculator.py": CHECKS},
        tests_pass,
    ),
}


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
                    timeout=280,
                )
                if body and self.path.startswith("/v1/responses"):
                    relay.note(json.loads(body), r)
                if body and self.path.startswith("/v1/messages"):
                    relay.note(json.loads(body), r)
                kind = r.headers.get("content-type", "application/json")
                self.send_response(r.status_code)
                self.send_header("content-type", kind)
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
        if "event-stream" in r.headers.get("content-type", ""):
            res = from_stream(r.text)
        elif OPENAI:
            res = from_openai(r.json())
        else:
            res = r.json()
        blocks, usage = res.get("content") or [], res.get("usage") or {}
        price = next(p for name, p in PRICES.items() if name in req["model"])
        cached = usage.get("cache_read_input_tokens") or 0
        written = usage.get("cache_creation_input_tokens") or 0
        read_in = usage.get("input_tokens") or 0
        out = usage.get("output_tokens") or 0
        self.calls.append(
            {
                "model": req["model"],
                "status": r.status_code,
                "tools": bool(req.get("tools")),
                "text": any(b["type"] == "text" and b.get("text") for b in blocks),
                "thinking": any(b.get("thinking") for b in blocks),
                "used": [b["name"] for b in blocks if b["type"] == "tool_use"],
                "in": read_in + cached + written,
                "out": out,
                "cost": (read_in + written * 1.25 + cached * 0.05) * price[0] / 1e6
                + out * price[1] / 1e6,
                "end": res.get("stop_reason"),
                "category": (res.get("stop_details") or {}).get("category"),
                "error": (res.get("error") or {}).get("message", "")[:200],
            }
        )


def from_openai(res: dict) -> dict:
    """Bring a response of OpenAI into the form of Anthropic's, as far as needed."""
    content = []
    for item in res.get("output") or []:
        if item["type"] == "function_call":
            content.append({"type": "tool_use", "name": item["name"]})
        elif item["type"] == "message":
            text = "".join(c.get("text", "") for c in item["content"])
            content.append({"type": "text", "text": text})
    usage = res.get("usage") or {}
    return {
        "content": content,
        "usage": usage,
        "stop_reason": res.get("status"),
        "error": res.get("error"),
    }


def from_stream(text: str) -> dict:
    """Put a streamed message back together, as far as this script needs it."""
    res: dict = {"content": [], "usage": {}}
    for line in text.splitlines():
        if not line.startswith("data: "):
            continue
        e = json.loads(line[6:])
        if e["type"] == "message_start":
            res["usage"].update(e["message"].get("usage") or {})
        elif e["type"] == "content_block_start":
            res["content"].append(e["content_block"])
        elif e["type"] == "content_block_delta":
            for key in ("text", "thinking"):
                if key in e["delta"]:
                    block = res["content"][e["index"]]
                    block[key] = block.get(key, "") + e["delta"][key]
        elif e["type"] == "message_delta":
            res.update({k: v for k, v in e["delta"].items() if v is not None})
            res["usage"].update(e.get("usage") or {})
        elif e["type"] == "error":
            res["error"] = e["error"]
    return res


def attempt(job: tuple[str, str, str, Path]) -> dict:
    model, strategy, task, folder = job
    prompt, files, is_solved = TASKS[task]
    relay = Relay()
    folder.mkdir(parents=True)
    for name, text in files.items():
        (folder / name).write_text(text)
    drop = ("SMART_LLM", "FAST_LLM", "REASONING", "PROMPT_STRATEGY")
    drop += ("ANTHROPIC",) if OPENAI else ("OPENAI",)
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    if OPENAI:
        env["OPENAI_API_BASE_URL"] = relay.url + "/v1"
    env.update(
        {} if OPENAI else {"ANTHROPIC_API_BASE_URL": relay.url},
        NONINTERACTIVE_MODE="true",
        PLAIN_OUTPUT="true",
        PROMPT_STRATEGY=strategy,
        SMART_LLM=model,
        FAST_LLM=FAST,
    )
    try:
        run = subprocess.run(
            [str(BIN / "autogpt"), "run", "--continuous", "--continuous-limit", "30"]
            + ["--skip-reprompt", "--skip-news"],
            input=prompt + "\n" + "\n" * 5,
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        said, code = run.stdout + run.stderr, str(run.returncode)
    except subprocess.TimeoutExpired as e:
        said, code = str(e.stdout) + str(e.stderr), "timed out"
    relay.server.shutdown()
    said = re.sub(r"\x1b\[[0-9;]*m", "", said)
    solved, finished = is_solved(folder), "Agent finished" in said
    errors = [x.strip() for x in said.splitlines() if re.search(r"\w+Error\b", x)]
    shown = re.findall(r"THOUGHTS:[ \t]*(.*)", said)
    steps = [c for c in relay.calls if c["tools"]]
    return {
        "strategy": strategy,
        "task": task,
        "works": solved and finished,
        "solved": solved,
        "finished": finished,
        "exit": code,
        "steps": len(steps),
        "refused": Counter(c["category"] for c in relay.calls if c["end"] == "refusal"),
        "ends": Counter(c["end"] for c in steps),
        "with_text": sum(c["text"] for c in steps),
        "with_thinking": sum(c["thinking"] for c in steps),
        "retries": said.count("Parsing attempt #"),
        "blank_thoughts": sum(not t.strip() for t in shown),
        "thoughts": len(shown),
        "denied": said.count("Permission denied"),
        "used": [n for c in steps for n in c["used"]],
        "bad": Counter((c["status"], c["error"]) for c in relay.calls if c["status"] != 200),
        "cost": sum(c["cost"] for c in relay.calls),
        "in": sum(c["in"] for c in relay.calls),
        "out": sum(c["out"] for c in relay.calls),
        "last_error": errors[-1][:260] if errors else "",
        "sample": next((t.strip()[:160] for t in shown if t.strip()), ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--strategies", default=",".join(STRATEGIES))
    parser.add_argument("--tasks", default="file")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    base = Path(mkdtemp(prefix="live-"))
    jobs = [
        (args.model, s, t, base / f"{s}-{t}-{i}")
        for i in range(args.repeat)
        for t in args.tasks.split(",")
        for s in args.strategies.split(",")
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(attempt, jobs))
    print(f"\nLIVE {args.model}")
    for r in results:
        print(
            f"LIVE   {'WORKS' if r['works'] else 'FAILS'}  {r['strategy']:19}{r['task']:7} "
            f"solved={r['solved']} finished={r['finished']} exit={r['exit']} "
            f"steps={r['steps']} refused={dict(r['refused'])} ends={dict(r['ends'])} "
            f"text={r['with_text']} thinking={r['with_thinking']} retries={r['retries']} "
            f"blank={r['blank_thoughts']}/{r['thoughts']} denied={r['denied']} "
            f"${r['cost']:.3f} used={r['used']}"
        )
        if r["bad"]:
            print(f"LIVE     bad: {dict(r['bad'])}")
        if r["last_error"]:
            print(f"LIVE     last error: {r['last_error']}")
        if r["sample"]:
            print(f"LIVE     says: {r['sample']}")
    total = {k: sum(r[k] for r in results) for k in ("cost", "in", "out", "retries")}
    refused = sum(sum(r["refused"].values()) for r in results)
    print(
        f"LIVE {args.model}: {sum(r['works'] for r in results)} of {len(results)} work, "
        f"{refused} refusals, {total['retries']} retries, {total['in']} tokens in, "
        f"{total['out']} out, ${total['cost']:.2f}"
    )


if __name__ == "__main__":
    main()
