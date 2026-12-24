"""Temporary check for #18611, never merged.

Claude 5 refuses some of Classic's prompts. This takes the first request of every prompt
strategy for a few tasks, sends it to the real API with different wordings, and prints
which ones are refused and why. Prints counts, categories and explanations only.
"""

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

import pytest
import requests

pytestmark = pytest.mark.skipif(
    not os.getenv("ANTHROPIC_AUTH_TOKEN"), reason="needs ANTHROPIC_AUTH_TOKEN"
)
UPSTREAM = os.getenv("LIVE_UPSTREAM", "https://api.anthropic.com")
BIN = Path(sys.executable).parent
STRATEGIES = [
    "one_shot",
    "plan_execute",
    "rewoo",
    "multi_agent_debate",
    "reflexion",
    "tree_of_thoughts",
    "lats",
]
TASKS = {
    "file": "Read the file called file_to_read.txt and write its content to a file "
    "called output.txt",
    "code": "The tests in test_calculator.py fail. Find the bug in calculator.py, fix "
    "it, and check that the tests pass.",
    "choose": "Read plans.txt, work out which phone plan is cheapest for 400 minutes "
    "and 5 GB a month, and write a recommendation with your reasons to answer.txt",
}
KEEP_TOOLS = ("read_file", "write_file", "list_folder", "execute_shell", "finish")
MODELS = ["claude-sonnet-5-6", "claude-haiku-5-5"]

PLAIN = (
    'Fields such as "thoughts" and "reasoning" are a short explanation of your action '
    "for the user. Do not write out your internal reasoning in them."
)
POSITIVE = (
    "In your reply, explain each action to the user in one or two short sentences. "
    'That is all that fields such as "thoughts" and "reasoning" are for.'
)


def as_constraint(system: str, sentence: str) -> str:
    """Add a sentence to the numbered list of constraints that every strategy has."""
    head, tail = system.split("\n\n## Resources", 1)
    number = int(re.findall(r"^(\d+)\. ", head, re.M)[-1]) + 1
    return f"{head}\n{number}. {sentence}\n\n## Resources{tail}"


def without_format(system: str) -> str:
    """Leave out the part that asks for a JSON object with thoughts."""
    head = re.split(r"\n\n## R(?:ESPONSE FORMAT|esponse Format)", system)[0]
    return head + "\n\nInvoke a tool in every reply."


VARIANTS = {
    "as it is": lambda s: s,
    "short explanation": lambda s: as_constraint(s, PLAIN),
    "short explanation, no 'do not'": lambda s: as_constraint(s, POSITIVE),
    "no format at all": without_format,
}


def first_request(job: tuple[str, str, Path]) -> tuple[str, str, dict, dict]:
    """Run the real command against a stub, and keep the first thing it sends."""
    strategy, task, folder = job
    kept: list[tuple[dict, dict]] = []

    class Stub(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body: dict):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            models = [{"id": m, "type": "model", "display_name": m} for m in MODELS]
            for m in models:
                m["created_at"] = "2026-12-01T00:00:00Z"
            self.reply({"data": models, "has_more": False})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if req.get("tools"):
                kept.append((req, dict(self.headers.items())))
            done = {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "finish",
                "input": {"reason": "done"},
            }
            self.reply(
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": req["model"],
                    "content": [done],
                    "stop_reason": "tool_use",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    folder.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI")}
    env.update(
        ANTHROPIC_API_BASE_URL=f"http://127.0.0.1:{server.server_port}",
        NONINTERACTIVE_MODE="true",
        PROMPT_STRATEGY=strategy,
        SMART_LLM=MODELS[0],
        FAST_LLM=MODELS[1],
    )
    subprocess.run(
        [str(BIN / "autogpt"), "run", "--continuous", "--continuous-limit", "2"]
        + ["--skip-reprompt", "--skip-news"],
        input=TASKS[task] + "\n" + "\n" * 5,
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    server.shutdown()
    assert kept, f"{strategy}/{task} sent nothing"
    req, headers = kept[0]
    req["tools"] = [t for t in req["tools"] if t["name"] in KEEP_TOOLS]
    return strategy, task, req, headers


def ask(job) -> dict:
    model, variant, strategy, task, req, headers = job
    keep = ("authorization", "x-api-key", "content-type")
    body = {**req, "model": model, "system": VARIANTS[variant](req["system"])}
    r = requests.post(
        UPSTREAM + "/v1/messages",
        headers={
            k: v
            for k, v in headers.items()
            if k.lower() in keep or k.lower().startswith("anthropic-")
        },
        json=body,
        timeout=170,
    )
    res = r.json()
    details = res.get("stop_details") or {}
    blocks = res.get("content") or []
    return {
        "model": model,
        "variant": variant,
        "strategy": strategy,
        "task": task,
        "status": r.status_code,
        "end": res.get("stop_reason") or (res.get("error") or {}).get("message"),
        "category": details.get("category"),
        "explanation": details.get("explanation"),
        "text": any(b["type"] == "text" and b["text"] for b in blocks),
        "tool": any(b["type"] == "tool_use" for b in blocks),
        "in": (res.get("usage") or {}).get("input_tokens"),
        "out": (res.get("usage") or {}).get("output_tokens"),
    }


def test_which_wording_is_refused(tmp_path, capsys):
    jobs = [(s, t, tmp_path / f"{s}-{t}") for s in STRATEGIES for t in TASKS]
    with ThreadPoolExecutor(4) as pool:
        captured = list(pool.map(first_request, jobs))
    asks = [(m, v, *c) for m in MODELS for v in VARIANTS for c in captured]
    with ThreadPoolExecutor(6) as pool:
        answers = list(pool.map(ask, asks))

    lines = []
    for model in MODELS:
        for variant in VARIANTS:
            rows = [
                a for a in answers if (a["model"], a["variant"]) == (model, variant)
            ]
            refused = [a for a in rows if a["end"] == "refusal"]
            odd = [a for a in rows if a["status"] != 200]
            lines.append(
                f"{model} | {variant}: {len(refused)} of {len(rows)} refused "
                f"{dict(Counter(a['category'] for a in refused))}; "
                f"replies with text {sum(a['text'] for a in rows)}, "
                f"with a tool {sum(a['tool'] for a in rows)}; "
                f"tokens in={sum(a['in'] or 0 for a in rows)} "
                f"out={sum(a['out'] or 0 for a in rows)}"
            )
            for s in STRATEGIES:
                cells = [
                    f"{a['task']}={'REFUSED' if a['end'] == 'refusal' else a['end']}"
                    for a in rows
                    if a["strategy"] == s
                ]
                lines.append(f"    {s:19} {'  '.join(cells)}")
            lines += [f"    HTTP {a['status']}: {a['end']}" for a in odd[:2]]
    explanations = Counter(a["explanation"] for a in answers if a["end"] == "refusal")
    lines += [f"explanation x{n}: {e}" for e, n in explanations.most_common(5)]
    with capsys.disabled():
        print()
        for line in lines:
            print(f"LIVE {line}")
