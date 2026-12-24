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
    "research": "Find out who first released AutoGPT and when, and write a one-page "
    "summary with sources to summary.md",
    "math": "A train leaves at 14:35 and arrives at 17:10 after a 20 minute stop. "
    "Work out its average speed over 210 km, show your working, and save it to "
    "speed.txt",
    "plan": "Plan a three-day trip to Oslo for two people with a budget of 800 euros "
    "and save the itinerary to trip.md",
}
KEEP_TOOLS = ("read_file", "write_file", "list_folder", "execute_shell", "finish")
SONNET, HAIKU = "claude-sonnet-5-6", "claude-haiku-5-5"
MODELS = [SONNET, HAIKU]
SAID = "The file holds one line, so copying it to the target is enough."

NEW_TO_OLD = {
    "mode": [
        (
            "You solve problems by exploring several approaches.\n"
            "Suggest different approaches, evaluate them, and select the best.",
            "You solve problems by exploring multiple reasoning paths.\n"
            "Generate diverse thoughts, evaluate them, and select the best path.",
        )
    ],
    "fields": [
        (
            "The approaches chosen to reach this point",
            "The reasoning path taken to reach this point",
        ),
        ("Why you chose this approach", "Current reasoning at this node"),
        ("How promising this approach is", "Self-evaluation of this reasoning path"),
    ],
    "request": [
        (
            "1. 'approach': what you would do, in one or two sentences\\n"
            "2. 'leads_to_action': whether it leads directly to an action\\n"
            "3. 'action_name' and 'action_arguments': the command, if it does",
            "1. The reasoning/thought\\n"
            "2. Whether it leads directly to an action (or needs more reasoning)\\n"
            "3. If it leads to an action, specify the command and arguments",
        )
    ],
}


def undo(req: dict, what: str) -> dict:
    """Take back one part of the new wording."""
    from autogpt.agents.agent import EXPLAIN_BRIEFLY

    system, messages = req["system"], json.dumps(req["messages"])
    if what == "constraint":
        system, n = re.subn(r"\n\d+\. " + re.escape(EXPLAIN_BRIEFLY), "", system)
        assert n == 1
        return {**req, "system": system}
    for new, old in NEW_TO_OLD[what]:
        assert new in system or new in messages, (what, new[:40])
        system, messages = system.replace(new, old), messages.replace(new, old)
    return {**req, "system": system, "messages": json.loads(messages)}


def block(text: str = "", tool: str = "finish", **arguments) -> list[dict]:
    arguments = arguments or {"reason": "done"}
    use = {"type": "tool_use", "id": "toolu_1", "name": tool, "input": arguments}
    return ([{"type": "text", "text": text}] if text else []) + ([use] if tool else [])


class Stub:
    """Answers with the given replies, then with "finish", and keeps the requests."""

    def __init__(self) -> None:
        self.kept: list[tuple[dict, dict]] = []
        self.replies: list[list[dict]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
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
                models = [
                    {
                        "id": m,
                        "type": "model",
                        "display_name": m,
                        "created_at": "2026-12-01T00:00:00Z",
                    }
                    for m in MODELS
                ]
                self.reply({"data": models, "has_more": False})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["content-length"])))
                content = [{"type": "text", "text": "Copied the file."}]
                if req.get("tools"):
                    stub.kept.append((req, dict(self.headers.items())))
                    content = stub.replies.pop(0) if stub.replies else block()
                n = len(stub.kept)
                for b in content:
                    if b["type"] == "tool_use":
                        b["id"] = f"toolu_{n}"
                self.reply(
                    {
                        "id": f"msg_{n}",
                        "type": "message",
                        "role": "assistant",
                        "model": req["model"],
                        "content": content,
                        "stop_reason": "tool_use",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    }
                )

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def last(self) -> tuple[dict, dict]:
        req, headers = self.kept[-1]
        tools = [t for t in req["tools"] if t["name"] in KEEP_TOOLS]
        return {**req, "tools": tools}, headers


def first_request(job: tuple[str, str, Path]) -> tuple[str, str, dict, dict]:
    """Run the real command against a stub, and take the first thing it sends."""
    strategy, task, folder = job
    stub = Stub()
    folder.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI")}
    env.update(
        ANTHROPIC_API_BASE_URL=stub.url,
        NONINTERACTIVE_MODE="true",
        PROMPT_STRATEGY=strategy,
        SMART_LLM=SONNET,
        FAST_LLM=HAIKU,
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
    stub.server.shutdown()
    assert stub.kept, f"{strategy}/{task} sent nothing"
    stub.kept = stub.kept[:1]
    return strategy, task, *stub.last()


async def later_requests(strategy: str, folder: Path, monkeypatch):
    """What a strategy sends after its first step, in each of its phases."""
    from autogpt.agent_factory.configurators import create_agent
    from autogpt.agents.prompt_strategies import (
        lats,
        multi_agent_debate,
        plan_execute,
        reflexion,
    )
    from autogpt.agents.prompt_strategies import tree_of_thoughts as tot
    from autogpt.agents.prompt_strategies.base import Reflection
    from autogpt.app.config import ConfigBuilder
    from autogpt.app.main import _configure_llm_provider

    from forge.file_storage.local import FileStorageConfiguration, LocalFileStorage

    stub = Stub()
    folder.mkdir()
    (folder / "file_to_read.txt").write_text("Hello World!")
    for name, value in {
        "ANTHROPIC_API_BASE_URL": stub.url,
        "NONINTERACTIVE_MODE": "true",
        "PROMPT_STRATEGY": strategy,
        "SMART_LLM": SONNET,
        "FAST_LLM": HAIKU,
    }.items():
        monkeypatch.setenv(name, value)
    config = ConfigBuilder.build_config_from_env(workspace=folder)
    storage = LocalFileStorage(
        FileStorageConfiguration(root=folder, restrict_to_root=False)
    )
    storage.initialize()
    agent = create_agent(
        agent_id="live",
        task=TASKS["file"],
        app_config=config,
        file_storage=storage,
        llm_provider=_configure_llm_provider(config),
    )
    s = agent.prompt_strategy
    schema = getattr(s, "response_schema", None) or getattr(s, "_response_schema")
    fields = schema.properties["thoughts"].properties
    example = {"string": SAID, "array": [SAID], "number": 0.8, "integer": 1}
    thoughts = {n: example.get(f.type.value, "") for n, f in fields.items()}
    text = json.dumps({"thoughts": thoughts})
    plan = {
        "rewoo": 'Plan: Read the file.\n#E1 = read_file(filename="file_to_read.txt")\n'
        'Plan: Write it.\n#E2 = write_file(filename="output.txt", contents=#E1)',
        "plan_execute": "1. Read the file - Command: read_file\n"
        "2. Write the content - Command: write_file\n3. Finish - Command: finish\n\n"
        + text,
    }.get(strategy, text)
    stub.replies = [
        block(
            plan,
            "" if strategy == "rewoo" else "read_file",
            filename="file_to_read.txt",
        ),
        block(text, "write_file", filename="output.txt", contents="Hello World!"),
    ]
    found = []
    for _ in range(2):
        await agent.execute(await agent.propose_action())

    async def only_propose() -> None:
        """Send the next request, and forget the action so that more can follow."""
        await agent.propose_action()
        agent.event_history.episodes.pop()

    await only_propose()
    found.append((f"{strategy}, after two steps", *stub.last()))

    async def take(name: str, **state) -> None:
        for attribute, value in state.items():
            setattr(s, attribute, value)
        sent = len(stub.kept)
        await only_propose()
        assert len(stub.kept) > sent, name
        found.append((f"{strategy}, {name}", *stub.last()))

    if strategy == "plan_execute":
        await take("replanning", current_phase=plan_execute.PlanExecutePhase.REPLANNING)
    if strategy == "reflexion":
        acted = {
            "last_action": {"name": "read_file", "arguments": {"filename": "a.txt"}},
            "last_result": "No such file: a.txt",
        }
        reflecting = reflexion.ReflexionPhase.REFLECTING
        await take("reflecting", current_phase=reflecting, **acted)
        s.config.reflection_format = "verbal"
        await take("reflecting, verbal", current_phase=reflecting, **acted)
        s.memory.add_reflection(
            Reflection(
                action_name="read_file",
                action_arguments={"filename": "a.txt"},
                result_summary="No such file",
                what_went_wrong="Wrong name",
                what_to_do_differently="List the folder first",
            )
        )
        await take("with lessons", current_phase=reflexion.ReflexionPhase.PROPOSING)
    if strategy == "tree_of_thoughts":
        options = [
            tot.ThoughtCandidate(thought=t, leads_to_action=True, action_name=a)
            for t, a in (
                ("Read the file first", "read_file"),
                ("List it", "list_folder"),
            )
        ]
        tree = tot.ThoughtTree(root_content="Initial problem analysis")
        tree.add_candidates(options)
        known = {"tree": tree, "pending_candidates": options}
        for mode in ("numeric", "categorical"):
            s.config.evaluation_mode = mode
            await take(
                f"evaluating, {mode}", current_phase=tot.ToTPhase.EVALUATING, **known
            )
        await take("selecting", current_phase=tot.ToTPhase.SELECTING, **known)
    if strategy == "lats":
        for phase in ("EXPANSION", "EVALUATION", "EXECUTION"):
            await take(phase.lower(), phase=lats.LATSPhase[phase])
    if strategy == "multi_agent_debate":
        s.debate_state.proposals = [
            multi_agent_debate.AgentProposal(
                agent_id=f"debater-{i}",
                action_name="read_file",
                action_args={"filename": "file_to_read.txt"},
                reasoning=SAID,
                confidence=0.8,
            )
            for i in (1, 2)
        ]
        for phase in ("CRITIQUE", "CONSENSUS", "EXECUTION"):
            await take(phase.lower(), phase=multi_agent_debate.DebatePhase[phase])
    stub.server.shutdown()
    return found


def ask(job) -> dict:
    model, group, name, req, headers = job
    keep = ("authorization", "x-api-key", "content-type")
    r = requests.post(
        UPSTREAM + "/v1/messages",
        headers={
            k: v
            for k, v in headers.items()
            if k.lower() in keep or k.lower().startswith("anthropic-")
        },
        json={**req, "model": model},
        timeout=170,
    )
    res = r.json()
    blocks, usage = res.get("content") or [], res.get("usage") or {}
    text = "".join(b["text"] for b in blocks if b["type"] == "text")
    return {
        "key": (model, group),
        "name": name,
        "status": r.status_code,
        "refused": res.get("stop_reason") == "refusal",
        "end": res.get("stop_reason") or (res.get("error") or {}).get("message"),
        "category": (res.get("stop_details") or {}).get("category"),
        "text": bool(text),
        "json": text.strip().startswith(("{", "[", "```")),
        "tool": any(b["type"] == "tool_use" for b in blocks),
        "in": usage.get("input_tokens") or 0,
        "out": usage.get("output_tokens") or 0,
    }


async def test_which_prompts_are_refused(tmp_path, monkeypatch, capsys):
    jobs = [(s, t, tmp_path / f"{s}-{t}") for s in STRATEGIES for t in TASKS]
    with ThreadPoolExecutor(4) as pool:
        first = list(pool.map(first_request, jobs))
    later = []
    for s in STRATEGIES:
        later += await later_requests(s, tmp_path / f"later-{s}", monkeypatch)

    asks = []
    for m in MODELS:
        asks += [(m, "first request", f"{s}/{t}", r, h) for s, t, r, h in first]
        asks += [(m, "later request", name, r, h) for name, r, h in later]
        asks += [
            (m, f"tree_of_thoughts, old {part}", t, undo(r, part), h)
            for part in ("constraint", *NEW_TO_OLD)
            for s, t, r, h in first
            if s == "tree_of_thoughts"
        ]
    asks += [
        (m, "first request", f"{s}/{t}", r, h)
        for m in ("claude-opus-5-6", "claude-fable-5-2")
        for s, t, r, h in first
        if t == "file"
    ]
    with ThreadPoolExecutor(6) as pool:
        answers = list(pool.map(ask, asks))

    lines = []
    for key in dict.fromkeys(a["key"] for a in answers):
        rows = [a for a in answers if a["key"] == key]
        refused = [f"{a['name']} ({a['category']})" for a in rows if a["refused"]]
        odd = [
            f"{a['name']}: {a['status']} {a['end']}" for a in rows if a["status"] != 200
        ]
        lines.append(
            f"{key[0]} | {key[1]}: {len(refused)} of {len(rows)} refused; text "
            f"{sum(a['text'] for a in rows)} (JSON {sum(a['json'] for a in rows)}), tool "
            f"{sum(a['tool'] for a in rows)}; in={sum(a['in'] for a in rows)} "
            f"out={sum(a['out'] for a in rows)}"
        )
        lines += [f"    refused: {x}" for x in refused] + [f"    odd: {x}" for x in odd]
    lines.append(f"later requests checked: {[name for name, _, _ in later]}")
    with capsys.disabled():
        print()
        for line in lines:
            print(f"LIVE {line}")
    mine = [a for a in answers if not a["key"][1].startswith("tree_of_thoughts, old")]
    assert not [a["name"] for a in mine if a["refused"]]
