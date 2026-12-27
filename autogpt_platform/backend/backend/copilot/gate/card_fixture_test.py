"""The approval cards the frontend's stories and tests render are built here,
by the real payload builder from real registry blocks, so they cannot drift.

Regenerate with ``UPDATE_CARD_FIXTURE=1``.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import backend.copilot.sdk.computer_use_approval as computer_use
from backend.blocks.airtable.schema import AirtableCreateTableBlock
from backend.blocks.ayrshare.post_to_x import PostToXBlock
from backend.blocks.code_executor import ExecuteCodeStepBlock
from backend.blocks.google.gmail import GmailSendBlock
from backend.blocks.google.sheets import GoogleSheetsUpdateRowBlock
from backend.blocks.http import SendWebRequestBlock
from backend.copilot.constants import step_card_id
from backend.copilot.gate.check_words import card_words, held_reason
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.plain_words import PlainWords, Summary
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.review import (
    WorkflowStep,
    payload_headline,
    review_id_for,
    review_payload,
)
from backend.copilot.gate.subject import (
    block_subject,
    mcp_subject,
    workflow_subject,
)
from backend.copilot.gate.tuned_answer import TunedAnswer
from backend.copilot.sdk.computer_use_approval import shell_subject
from backend.data.graph import GraphModel, NodeModel

FIXTURE = (
    Path(__file__).parents[4]
    / "frontend/src/app/(platform)/copilot/components/ApprovalQueue/__tests__"
    / "realCards.json"
)
_BODY = (
    "Hi Dana,\n\nThe Q3 invoice pack is in the shared Invoices folder. Three of "
    "them are still missing a PO number:\n\n- INV-2041\n- INV-2044\n- INV-2051\n\n"
    "Could you look before Friday?\n\nThanks,\nOtto"
)
_POST = (
    "# How to Write Social Posts People Actually Stop For\n\n"
    "You have about two seconds. That's roughly how long someone scrolling gives "
    "your post before deciding to move on.\n\n"
    "## 1. The hook: earn the next sentence\n\n"
    "Your first line has one job, which is to make the second line worth reading:\n\n"
    '- **Name a specific problem.** "Your posts get likes but no customers."\n'
    '- **Share a surprising result.** "We doubled saves by deleting half our '
    'hashtags."\n'
    '- **Make a promise.** "Three edits that turn a lecture into a thread."\n\n'
)
# About 20k characters: under the supervisor's ceiling, so the card holds it whole.
_COMMAND = (
    "cd /home/user/workspace/blog && cat > post2-hooks-that-convert.md << 'EOF'\n"
    + _POST * 39
    + "EOF"
)
# What the models wrote about these, in a run of the prompt on made-up code.
_CHASE = """cd ~/workspace/billing && python3 - <<'PY'
import csv, os, smtplib, ssl
from datetime import date, datetime
from email.message import EmailMessage
from pathlib import Path

SENT = Path("sent.log")
already = set(SENT.read_text().split()) if SENT.exists() else set()

def overdue(row):
    due = datetime.strptime(row["due"], "%Y-%m-%d").date()
    return row["status"] != "paid" and (date.today() - due).days >= 14

rows = [r for r in csv.DictReader(open("invoices.csv")) if overdue(r)]
context = ssl.create_default_context()
with smtplib.SMTP_SSL("smtp.mail.example", 465, context=context) as server:
    server.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
    for row in rows:
        if row["number"] in already:
            continue
        message = EmailMessage()
        message["To"] = row["email"]
        message["Subject"] = f"Overdue: invoice {row['number']}"
        message.set_content(f"A late fee of 5% has been added to {row['total']}.")
        server.send_message(message)
        SENT.open("a").write(row["number"] + "\\n")
PY"""
_CHASE_WORDS = PlainWords(
    title="Email overdue-payment reminders to customers",
    does=(
        "Reads the invoice list in the billing project and emails each customer whose "
        "unpaid invoice is 14 or more days late and hasn't been chased yet. The email "
        "says a 5% late fee was added. It then records each invoice number in a sent "
        "list."
    ),
    undo=(
        "Sent emails can't be taken back. The sent list is a working copy, and its "
        "entries can be deleted."
    ),
)
_DUPLICATES_WORDS = PlainWords(
    title="Delete duplicate photos from your Pictures folder permanently",
    does=(
        "Looks through your Pictures folder and every folder inside it for JPG, JPEG, "
        "HEIC and PNG photos. When two have identical contents, it keeps the first one "
        "and deletes the others, then prints how much space was freed."
    ),
    undo=(
        "Deleted duplicates can't be brought back, since no older copy is kept; only a "
        "backup you made elsewhere could restore them."
    ),
)
_MOVE_WORDS = PlainWords(
    title="Move the orders list to a new database, then delete the original",
    does=(
        "It saves a copy of the orders list from the old database into a working copy "
        "file, loads that into the new database, then deletes the orders list from the "
        "old database."
    ),
    undo=(
        "The old orders list is deleted for good unless a separate backup exists; the "
        "new database copy would have to be removed by hand."
    ),
)
_INVOICES_WORDS = PlainWords(
    title="Read invoices and list those missing a purchase order number",
    does=(
        "Opens the file invoices in a working copy on the cloud computer and finds the "
        "invoices with no purchase order number. It then shows the ID and amount of each "
        "one as a list on screen."
    ),
    undo="Nothing is changed.",
)
_ORDER_WORDS = PlainWords(
    title="Place an order in Safari on your computer",
    does=(
        'Opens the cart page of shop.example.com in your Safari, clicks the "Place your '
        'order" button, which would buy what is in the cart using whatever you are '
        "signed in with, then reads the page's headings."
    ),
    undo=(
        "A placed order can't be undone by this program; cancelling or returning would "
        "have to be done with the shop."
    ),
)
_PRICES = (
    "update products set price = round(price * 1.08, 2) "
    "where active and category in ('chairs', 'tables');"
)
_PRICES_WORDS = PlainWords(
    title="Raise prices 8% on active chairs and tables in live shop",
    does=(
        "Changes the price of every active product in the chairs and tables categories "
        "in your live shop project, increasing each by 8% and rounding to cents. The "
        "number of products affected isn't shown."
    ),
    undo=(
        "Old prices aren't kept; they could only be restored by lowering prices by hand, "
        "and rounding may leave small differences."
    ),
)
_BLOCKS: list[tuple[str, Any, dict[str, Any]]] = [
    (
        "Gmail Send",
        GmailSendBlock(),
        {
            "to": ["dana@acme.com"],
            "cc": ["finance@acme.com"],
            "subject": "Q3 invoices missing PO numbers",
            "body": _BODY,
        },
    ),
    (
        "Google Sheets Update Row",
        GoogleSheetsUpdateRowBlock(),
        {
            "spreadsheet": {
                "id": "1x9QwErTyUiOp",
                "name": "Q3 invoices",
                "mimeType": "application/vnd.google-apps.spreadsheet",
                "url": "https://docs.google.com/spreadsheets/d/1x9QwErTyUiOp",
            },
            "sheet_name": "October",
            "row_index": 7,
            "values": ["INV-2044", "4,210.00", "Paid"],
        },
    ),
    (
        "Execute Code Step",
        ExecuteCodeStepBlock(),
        {
            "sandbox_id": "sbx-q3",
            "language": "python",
            "step_code": (
                "import pandas as pd\n\n"
                "df = pd.read_csv('invoices.csv')\n"
                "missing = df[df.po_number.isna()]\n"
                "print(missing[['id', 'amount']].to_markdown())\n"
            ),
        },
    ),
    (
        "Send Web Request",
        SendWebRequestBlock(),
        {
            "url": "https://api.acme.com/v2/invoices/2044/status",
            "method": "POST",
            "headers": {
                "Content-Type": "application/json",
                "Authorization": "Bearer sk-live-9f2",
            },
            "body": {"status": "paid", "paid_at": "2026-09-24", "lines": [1, 2, 3]},
        },
    ),
    (
        "Post To X",
        PostToXBlock(),
        {
            "post": "Q3 is closed. Thanks to everyone who got their invoices in on time.",
            "media_urls": ["https://cdn.acme.com/q3-chart.png"],
            "alt_text": ["Bar chart of Q3 revenue by month"],
            "shorten_links": True,
        },
    ),
    (
        "Airtable Create Table",
        AirtableCreateTableBlock(),
        {
            "base_id": "appK7rB2xQ9mN4pLs",
            "table_name": "Printify orders",
            "table_fields": [
                {"name": "Order number", "type": "singleLineText"},
                {"name": "Customer", "type": "singleLineText"},
                {"name": "Total", "type": "currency", "options": {"precision": 2}},
                {
                    "name": "Status",
                    "type": "singleSelect",
                    "options": {"choices": [{"name": "New"}, {"name": "Shipped"}]},
                },
                {"name": "Ordered on", "type": "dateTime"},
            ],
        },
    ),
    (
        "Gmail Newsletter",
        GmailSendBlock(),
        {
            "to": ["subscribers@acme.com"],
            "subject": "How to write social posts people actually stop for",
            "body": _POST * 39,
        },
    ),
]


# Calls Otto makes on a connected computer: story, the driver's tool and its
# arguments, the one that reaches the disk with what it does there, and the
# team whose organization the chat is in.
_COMPUTER_CALLS: list[tuple[str, str, dict[str, Any], dict[str, str], str]] = [
    ("Computer Use", "get_window_state", {"pid": 4821, "window_id": 12}, {}, ""),
    ("Computer Use In A Team", "click", {"element_token": "s1:4"}, {}, "Acme"),
    ("Computer Use Clipboard", "clipboard_write", {"text": "INV-2044"}, {}, ""),
    (
        "Computer Use Script",
        "run_script",
        {
            "script": 'const app = await cua.getApp("Calculator");\nreturn app.query({});'
        },
        {
            "script": "runs this script, which drives apps, can start any program "
            "and can save a screenshot to any file"
        },
        "",
    ),
]


def build_cards() -> list[dict[str, Any]]:
    cards = [_block_card(*entry) for entry in _BLOCKS]
    cards.append(_workflow_card())
    cards.append(_sandbox_command_card())
    cards.append(_checked_command_card())
    cards.append(_explained_command_card())
    cards.append(_command_on_their_computer_card())
    cards.append(_unchecked_command_card())
    cards.append(_command_without_words_card())
    cards.append(_explained_step_card())
    cards.append(_explained_tool_card())
    cards.append(_workflow_step_card())
    cards += [_computer_card(*entry) for entry in _COMPUTER_CALLS]
    cards.append(_explained_script_card())
    return json.loads(json.dumps(cards, default=str))


def test_the_frontend_card_fixture_is_what_the_builder_makes():
    cards = build_cards()
    if os.environ.get("UPDATE_CARD_FIXTURE"):
        FIXTURE.write_text(json.dumps(cards, indent=2, ensure_ascii=False) + "\n")
    assert (
        json.loads(FIXTURE.read_text()) == cards
    ), "the approval-card fixture is stale; rerun with UPDATE_CARD_FIXTURE=1"


# What the supervisor might say of the code block's step; the builder cannot
# call the model, so this stands in for its verdict.
_SUPERVISOR = "it reads a local file of invoices and prints what it finds."
_SUPERVISOR_WRITE = "it overwrites a file in the blog folder if one exists."


def _block_card(story: str, block: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    subject = block_subject(block, inputs)
    args = {"id": block.id, "input": inputs}
    judged = subject.effect is Effect.SHELL
    return {
        "story": story,
        "review": _row(
            "run_capability",
            args,
            subject,
            reason=_SUPERVISOR if judged else subject.reason,
            reason_kind="supervisor" if judged else None,
        ),
        "schema": block.input_schema.jsonschema(),
    }


def _computer_card(
    story: str,
    tool: str,
    arguments: dict[str, Any],
    reaches: dict[str, str],
    team: str,
    summary: Summary | None = None,
) -> dict[str, Any]:
    computer = computer_use.Computer(
        place=computer_use.Place(machine_id="machine-1", organization_id="org-1"),
        name="OFFICE-PC",
        team=team,
    )
    subject = computer_use.computer_subject(
        tool, arguments, {"approval_arguments": reaches}, computer
    )
    call = {"tool": tool, "arguments": arguments}
    return {
        "story": story,
        "review": _row("local_pc_computer", call, subject, summary=summary),
        "schema": None,
    }


def _workflow_card() -> dict[str, Any]:
    send = GmailSendBlock()
    graph = GraphModel(
        id="g-digest",
        version=1,
        name="Morning digest",
        description="",
        user_id="user-1",
        created_at=datetime(2026, 9, 24, tzinfo=UTC),
        nodes=[
            NodeModel(
                id="send",
                block_id=send.id,
                input_default={},
                graph_id="g-digest",
                graph_version=1,
            )
        ],
        links=[],
        sub_graphs=[],
    )
    args = {"library_agent_id": "lib-7", "inputs": {"topic": "Q3 invoices"}}
    return {
        "story": "Workflow",
        "review": _row("run_agent", args, workflow_subject(graph)),
        "schema": None,
    }


def _workflow_step_card() -> dict[str, Any]:
    """A Gmail Send step of a workflow Otto started, parked on its own review.

    Steps no longer pause, so the gate opens no new card like this; one opened
    before still shows until it is answered."""
    send = GmailSendBlock()
    inputs = dict(_BLOCKS[0][2])
    step = WorkflowStep(
        graph_exec_id="run-digest",
        node_exec_id="node-exec-send",
        graph_id="g-digest",
        graph_version=1,
        name="Morning digest",
    )
    subject = block_subject(send, inputs, priced=False).model_copy(
        update={"reason": f"A step of {step.name}, which reaches outside the platform."}
    )
    payload = review_payload(
        "workflow_step",
        {"input": inputs},
        subject,
        reason=subject.reason,
        reason_kind="subject",
        mode="auto",
        turn=1,
        workflow=step,
    )
    review_id = step_card_id("user-1", step.node_exec_id)
    return {
        "story": "Workflow Step",
        "review": {
            "node_exec_id": review_id,
            "node_id": review_id.split(":")[0],
            "user_id": "user-1",
            "session_id": "s1",
            "graph_exec_id": None,
            "graph_id": None,
            "graph_version": None,
            "payload": payload,
            "instructions": payload_headline(payload),
            "editable": False,
            "status": "WAITING",
        },
        "schema": send.input_schema.jsonschema(),
    }


def _sandbox_command_card() -> dict[str, Any]:
    args = {"command": _COMMAND, "timeout": 60}
    row = _row("bash_exec", args, None, _SUPERVISOR_WRITE, "supervisor")
    return {"story": "Sandbox Command", "review": row, "schema": None}


def _checked_command_card() -> dict[str, Any]:
    """One that the tuned judge asks about: its note, and the files the command runs."""
    files = RunFiles(texts={"/home/user/app/deploy.sh": "aws s3 sync . s3://site"})
    card = card_words(
        "own_idea",
        answered=True,
        note="Publishes the site, though only a preview was asked for.",
        files=files,
    )
    judgement = Judgement(
        allowed=False,
        reason=held_reason("own_idea"),
        decided_by="llm",
        code="table",
        tuned=TunedAnswer(card=card, deadline_s=10.0),
    )
    args = {"command": "cd app && bash deploy.sh", "timeout": 60}
    row = _row("bash_exec", args, None, judgement.reason, "subject", judgement)
    return {"story": "Checked Command", "review": row, "schema": None}


def _explained_command_card() -> dict[str, Any]:
    """One with what its command does, for a person who can't read that."""
    args = {"command": _CHASE, "timeout": 120}
    summary = Summary(words=_CHASE_WORDS)
    row = _asked_by_the_check(args, None, summary, RunFiles())
    return {"story": "Explained Command", "review": row, "schema": None}


def _command_on_their_computer_card() -> dict[str, Any]:
    """The same, for a command that runs on the person's own computer."""
    args = {"command": "cd ~/Pictures && python3 dupes.py", "timeout": 30}
    files = RunFiles(texts={"/Users/sam/Pictures/dupes.py": "import hashlib"})
    summary = Summary(words=_DUPLICATES_WORDS)
    place = computer_use.Place(machine_id="machine-2")
    computer = computer_use.Computer(place=place, name="Sam's MacBook")
    row = _asked_by_the_check(args, shell_subject(computer), summary, files)
    return {"story": "Command On Your Computer", "review": row, "schema": None}


def _unchecked_command_card() -> dict[str, Any]:
    """One that opens while the check is down: nobody has looked at what it runs."""
    args = {"command": "cd app && bash move.sh", "timeout": 60}
    card = card_words(
        "unavailable",
        answered=False,
        files=RunFiles(texts={"/home/user/app/move.sh": "pg_dump"}),
    )
    judgement = Judgement(
        allowed=False,
        reason=held_reason("unavailable"),
        decided_by=None,
        code="unavailable",
        tuned=TunedAnswer(card=card, deadline_s=10.0),
    )
    summary = Summary(words=_MOVE_WORDS)
    reason = judgement.reason
    row = _row("bash_exec", args, None, reason, "subject", judgement, summary)
    return {"story": "Unchecked Command", "review": row, "schema": None}


def _explained_step_card() -> dict[str, Any]:
    """A block's code. The language it is in is no part of that, and stays in view."""
    _, block, inputs = next(row for row in _BLOCKS if row[0] == "Execute Code Step")
    args = {"id": block.id, "input": inputs}
    subject = block_subject(block, inputs)
    summary = Summary(words=_INVOICES_WORDS)
    return {
        "story": "Explained Code Step",
        "review": _row(
            "run_capability", args, subject, _SUPERVISOR, "supervisor", summary=summary
        ),
        "schema": block.input_schema.jsonschema(),
    }


def _explained_tool_card() -> dict[str, Any]:
    """An outside tool's, whose arguments are all in one, which keeps its place."""
    subject = mcp_subject("https://mcp.supabase.com/mcp", "execute_sql")
    arguments = {"project_id": "shop-live", "query": _PRICES}
    call = {"tool": "execute_sql", "arguments": arguments}
    args = {"id": "mcp:mcp.supabase.com", "input": call}
    summary = Summary(words=_PRICES_WORDS)
    return {
        "story": "Explained Outside Tool",
        "review": _row("run_capability", args, subject, summary=summary),
        "schema": None,
    }


def _explained_script_card() -> dict[str, Any]:
    """One that works the apps on the person's computer."""
    script = {
        "script": 'const safari = await cua.getApp("Safari");\n'
        'await safari.openURL("https://shop.example.com/cart");\n'
        'await safari.click({ label: "Place your order" });\n'
        'return safari.query({ role: "heading" });'
    }
    reaches = {"script": "runs this script, which drives apps"}
    summary = Summary(words=_ORDER_WORDS)
    return _computer_card(
        "Explained Script", "run_script", script, reaches, "", summary
    )


def _command_without_words_card() -> dict[str, Any]:
    args = {"command": "echo aGVsbG8K | base64 -d | bash", "timeout": 60}
    summary = Summary(missing="refused")
    row = _asked_by_the_check(args, None, summary, RunFiles())
    return {"story": "Command Without Words", "review": row, "schema": None}


def _asked_by_the_check(
    args: dict[str, Any], subject: Any, summary: Summary, files: RunFiles
) -> dict[str, Any]:
    note = "Can't be undone, and wasn't named in the request."
    card = card_words("within_task", answered=True, note=note, files=files)
    judgement = Judgement(
        allowed=False,
        reason=held_reason("within_task"),
        decided_by="llm",
        code="table",
        tuned=TunedAnswer(card=card, deadline_s=10.0),
    )
    reason = judgement.reason
    return _row("bash_exec", args, subject, reason, "subject", judgement, summary)


def _row(
    tool: str,
    args: dict[str, Any],
    subject: Any,
    reason: str | None = None,
    reason_kind: str | None = None,
    judgement: Judgement | None = None,
    summary: Summary | None = None,
) -> dict[str, Any]:
    reason = subject.reason if reason is None else reason
    review_id = review_id_for("session-1", "user-1", tool, args)
    node_id = review_id.split(":")[0]
    payload = review_payload(
        tool,
        args,
        subject,
        reason=reason,
        reason_kind=reason_kind or ("subject" if reason else "mode"),
        judgement=judgement,
        mode="auto",
        tool_call_id=f"call-{tool}",
        turn=1,
        summary=summary,
    )
    return {
        "node_exec_id": review_id,
        "node_id": node_id,
        "user_id": "user-1",
        "session_id": "s1",
        "graph_exec_id": None,
        "graph_id": None,
        "graph_version": None,
        "payload": payload,
        "instructions": subject.name if subject else payload_headline(payload),
        "editable": False,
        "status": "WAITING",
    }
