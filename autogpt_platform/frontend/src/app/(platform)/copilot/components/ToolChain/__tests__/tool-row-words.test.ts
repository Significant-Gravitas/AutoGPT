import type { ToolUIPart } from "ai";
import { describe, expect, it } from "vitest";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { backendToastCopy } from "../../../copilotStreamErrorHandlers";
import {
  getAnimationText,
  getToolCategory,
} from "../../../tools/GenericTool/helpers";
import { subWorkHeading } from "../../../tools/GenericTool/subWorkWords";
import { desktopStartFailure } from "../../ArtifactPanel/components/desktopStartFailure";
import { modeOptions } from "../../ChatInput/components/AutopilotModeSelector/helpers";
import {
  builtInCategory,
  openSubWorkLabel,
  stepCountLabel,
  stopSubWorkWords,
  subWorkCardName,
  unnamedStepName,
} from "../cardWords";
import { type ChainRow, getChainHeading } from "../helpers";
import { getCatalogLabel } from "../toolCatalog";

// A hand-written prompt of the kind Otto sends a part of the task: it names
// how the platform runs the work, which the customer never reads.
const ID = "f8d2f28d-1c6e-4b8a-9d3e-2a7b5c4d6e8f";
const PROMPT = `Use block:${ID} via run_capability to find the right person at each studio.`;
const TITLE = "Find the right person";
const SUB = { prompt: PROMPT, title: TITLE };
const NAMED = { displayName: "SendEmailBlock" };

const TOOL_WORDS = /\b(subtasks?|sub-sessions?|blocks?|sandbox(es)?)\b/i;
const A_UUID = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i;

function part(
  tool: string,
  state: string,
  input: unknown,
  output?: unknown,
): ToolUIPart {
  return {
    type: `tool-${tool}`,
    toolCallId: `call-${tool}`,
    state,
    input,
    output,
    ...(state === "output-error" && { errorText: "it broke" }),
  } as ToolUIPart;
}

function rowText(p: ToolUIPart, tasksOn: boolean) {
  const tool = p.type.replace(/^tool-/, "");
  return getAnimationText(p, getToolCategory(tool), tasksOn);
}

function catalog(
  tool: string,
  input: unknown,
  state: "running" | "done" | "error",
  tasksOn: boolean,
  context = {},
) {
  return getCatalogLabel(tool, input, state, context, tasksOn)?.text;
}

const blockRow: ChainRow = {
  key: "row-block",
  category: "block",
  text: "Ran a step",
  state: "done",
};

type Words = (tasksOn: boolean) => string | undefined;

// [what, the words, with tasks on, with tasks off (today's, exactly)]
const TABLE: [string, Words, string, string][] = [
  // The tool chain's rows (the catalog).
  [
    "find_block running",
    (on) => catalog("find_block", { query: "send an email" }, "running", on),
    'Looking for what can help with "send an email"…',
    'Finding blocks for "send an email"…',
  ],
  [
    "find_block done",
    (on) => catalog("find_block", { query: "send an email" }, "done", on),
    'Looked for what can help with "send an email"',
    'Found blocks for "send an email"',
  ],
  [
    "find_block done with no query",
    (on) => catalog("find_block", {}, "done", on),
    "Found what can help",
    "Found blocks for",
  ],
  [
    "run_sub_session running",
    (on) => catalog("run_sub_session", SUB, "running", on),
    'Starting a part of the task: "Find the right person"…',
    `Delegating subtask: "Use block:${ID.slice(0, 35)}…"…`,
  ],
  [
    "run_sub_session done",
    (on) => catalog("run_sub_session", SUB, "done", on),
    'Finished a part of the task: "Find the right person"',
    `Subtask completed: "Use block:${ID.slice(0, 35)}…"`,
  ],
  [
    "run_sub_session failed",
    (on) => catalog("run_sub_session", SUB, "error", on),
    'Failed while starting a part of the task: "Find the right person"',
    `Failed while delegating subtask: "Use block:${ID.slice(0, 35)}…"`,
  ],
  [
    "run_sub_session done with no title",
    (on) => catalog("run_sub_session", { prompt: PROMPT }, "done", on),
    "Finished a part of the task",
    `Subtask completed: "Use block:${ID.slice(0, 35)}…"`,
  ],
  [
    "run_sub_session running with a title that names a block",
    (on) =>
      catalog(
        "run_sub_session",
        { prompt: PROMPT, title: `Run block:${ID}` },
        "running",
        on,
      ),
    "Starting a part of the task…",
    `Delegating subtask: "Use block:${ID.slice(0, 35)}…"…`,
  ],
  [
    "get_sub_session_result running",
    (on) =>
      catalog("get_sub_session_result", { sub_session_id: ID }, "running", on),
    "Checking on a part of the task…",
    "Checking the sub-session's progress…",
  ],
  [
    "get_sub_session_result done",
    (on) =>
      catalog("get_sub_session_result", { sub_session_id: ID }, "done", on),
    "Caught up on a part of the task",
    "Caught up with the sub-session",
  ],
  [
    "run_block running",
    (on) => catalog("run_block", { block_id: ID }, "running", on, NAMED),
    'Running "Send Email"…',
    'Running block "Send Email"…',
  ],
  [
    "run_block done",
    (on) => catalog("run_block", { block_id: ID }, "done", on, NAMED),
    'Ran "Send Email"',
    'Ran block "Send Email"',
  ],
  [
    "run_block running with no name",
    (on) => catalog("run_block", { block_id: ID }, "running", on),
    "Running a step…",
    "Running block…",
  ],
  [
    "run_block done with no name",
    (on) => catalog("run_block", { block_id: ID }, "done", on),
    "Ran a step",
    "Ran block",
  ],
  [
    "continue_run_block running",
    (on) =>
      catalog("continue_run_block", { review_id: ID }, "running", on, NAMED),
    'Continuing "Send Email"…',
    'Continuing block run "Send Email"…',
  ],
  [
    "continue_run_block done with no name",
    (on) => catalog("continue_run_block", { review_id: ID }, "done", on),
    "Continued a step",
    "Continued block run",
  ],
  [
    "run_capability running with no name",
    (on) => catalog("run_capability", { id: `block:${ID}` }, "running", on),
    "Running a step…",
    `Running "block:${ID}"…`,
  ],
  [
    "run_capability done",
    (on) => catalog("run_capability", { id: `block:${ID}` }, "done", on, NAMED),
    'Ran "Send Email"',
    'Ran "Send Email"',
  ],
  [
    "resume_capability running",
    (on) => catalog("resume_capability", { id: ID }, "running", on, NAMED),
    'Continuing "Send Email"…',
    'Resuming "Send Email"…',
  ],
  [
    "resume_capability done with no name",
    (on) => catalog("resume_capability", { id: ID }, "done", on),
    "Continued a step",
    "Resumed",
  ],
  [
    "describe_capability done",
    (on) => catalog("describe_capability", { id: `block:${ID}` }, "done", on),
    "Read how a step works",
    `Read capability "block:${ID}"`,
  ],
  // The chain's summary verbs.
  [
    "a settled chain that ran a step",
    (on) => getChainHeading([blockRow], false, on),
    "Ran steps",
    "Ran blocks",
  ],
  // The generic row (a part of the task outside the catalog, and the SDK's
  // own helper runs), every status.
  [
    "run_sub_session starting with its title",
    (on) => rowText(part("run_sub_session", "input-available", SUB), on),
    "Working on “Find the right person”…",
    "Running Subtask…",
  ],
  [
    "run_sub_session starting with no title",
    (on) =>
      rowText(
        part("run_sub_session", "input-available", { prompt: PROMPT }),
        on,
      ),
    "Starting a part of the task…",
    "Running Subtask…",
  ],
  [
    "run_sub_session in the background",
    (on) =>
      rowText(
        part("run_sub_session", "output-available", SUB, {
          status: "running",
          background_task_id: "bg-1",
          sub_session_id: ID,
        }),
        on,
      ),
    "Started “Find the right person” in the background",
    "Subtask completed",
  ],
  [
    "run_sub_session still running",
    (on) =>
      rowText(
        part(
          "run_sub_session",
          "output-available",
          { prompt: PROMPT },
          {
            status: "running",
            sub_session_id: ID,
          },
        ),
        on,
      ),
    "A part of the task is still running…",
    "Subtask completed",
  ],
  [
    "run_sub_session finished",
    (on) =>
      rowText(
        part("run_sub_session", "output-available", SUB, {
          status: "completed",
          sub_session_id: ID,
        }),
        on,
      ),
    "Finished “Find the right person”",
    "Subtask completed",
  ],
  [
    "run_sub_session finished with no title",
    (on) =>
      rowText(
        part(
          "run_sub_session",
          "output-available",
          { prompt: PROMPT },
          {
            status: "completed",
            sub_session_id: ID,
          },
        ),
        on,
      ),
    "Finished a part of the task",
    "Subtask completed",
  ],
  [
    "run_sub_session stopped",
    (on) =>
      rowText(
        part("run_sub_session", "output-available", SUB, {
          status: "cancelled",
          sub_session_id: ID,
        }),
        on,
      ),
    "A part of the task was stopped",
    "Subtask completed",
  ],
  [
    "run_sub_session failed",
    (on) => rowText(part("run_sub_session", "output-error", SUB), on),
    "A part of the task failed",
    "Subtask failed",
  ],
  [
    "get_sub_session_result checking",
    (on) =>
      rowText(
        part("get_sub_session_result", "input-available", {
          sub_session_id: ID,
        }),
        on,
      ),
    "Checking on a part of the task…",
    "Running Subtask result…",
  ],
  [
    "get_sub_session_result still running",
    (on) =>
      rowText(
        part(
          "get_sub_session_result",
          "output-available",
          { sub_session_id: ID },
          { status: "running", sub_session_id: ID },
        ),
        on,
      ),
    "A part of the task is still running…",
    "Subtask result completed",
  ],
  [
    "get_sub_session_result came back",
    (on) =>
      rowText(
        part(
          "get_sub_session_result",
          "output-available",
          { sub_session_id: ID },
          { status: "completed", sub_session_id: ID },
        ),
        on,
      ),
    "A part of the task came back",
    "Subtask result completed",
  ],
  [
    "get_sub_session_result failed",
    (on) =>
      rowText(
        part("get_sub_session_result", "output-error", { sub_session_id: ID }),
        on,
      ),
    "A part of the task failed",
    "Subtask result failed",
  ],
  [
    "the SDK's helper run starting",
    (on) =>
      rowText(
        part("Task", "input-available", {
          description: "Read the studio list",
          prompt: PROMPT,
        }),
        on,
      ),
    "Working on “Read the studio list”…",
    "Running subtask: Read the studio list",
  ],
  [
    "the SDK's helper run in the background",
    (on) =>
      rowText(
        part(
          "Agent",
          "output-available",
          { prompt: PROMPT },
          { isAsync: true, agentId: ID },
        ),
        on,
      ),
    "Started a part of the task in the background",
    `Subtask started (background): ${PROMPT.slice(0, 60)}…`,
  ],
  [
    "the SDK's helper run finished",
    (on) =>
      rowText(
        part(
          "Task",
          "output-available",
          { description: "Read the studio list", prompt: PROMPT },
          { agentId: ID },
        ),
        on,
      ),
    "Finished “Read the studio list”",
    "Subtask completed: Read the studio list",
  ],
  [
    "the SDK's helper run checked on",
    (on) => rowText(part("TaskOutput", "input-available", { agentId: ID }), on),
    "Checking on a part of the task…",
    `Checking subtask ${ID}…`,
  ],
  [
    "the SDK's helper run still running",
    (on) =>
      rowText(
        part(
          "TaskOutput",
          "output-available",
          { agentId: ID },
          { retrieval_status: "timeout" },
        ),
        on,
      ),
    "A part of the task is still running…",
    "Subtask still running…",
  ],
  [
    "the SDK's helper run came back",
    (on) =>
      rowText(
        part(
          "TaskOutput",
          "output-available",
          { agentId: ID },
          { retrieval_status: "success" },
        ),
        on,
      ),
    "A part of the task came back",
    "Subtask result received",
  ],
  [
    "the SDK's helper run failed",
    (on) => rowText(part("Task", "output-error", { prompt: PROMPT }), on),
    "A part of the task failed",
    "Subtask failed",
  ],
  // The cards under the rows.
  [
    "a workflow preview's count",
    (on) => stepCountLabel(4, on),
    "4 steps",
    "4 blocks",
  ],
  [
    "a workflow preview's count of one",
    (on) => stepCountLabel(1, on),
    "1 step",
    "1 block",
  ],
  [
    "a part of the task's card",
    (on) => subWorkCardName(true, on),
    "A part of the task",
    "Background subtask",
  ],
  [
    "a part of the task's card while the chat waits on it",
    (on) => subWorkCardName(false, on),
    "A part of the task",
    "Expert",
  ],
  [
    "a teammate's card whose Expert is not known",
    (on) => subWorkCardName(false, on, true),
    "Expert",
    "Expert",
  ],
  ["an unnamed step's card", (on) => unnamedStepName(on), "A step", "Block"],
  [
    "a built-in step's chip",
    (on) => builtInCategory(on),
    "built-in",
    "building block",
  ],
  [
    "the link to a part of the task's chat",
    (on) => openSubWorkLabel(on),
    "Open its chat",
    "Open sub-session",
  ],
  [
    "the stop button's toast",
    (on) => stopSubWorkWords(on).failed,
    "Could not stop this part of the task",
    "Could not stop subtask",
  ],
  [
    "the stop button's name",
    (on) => stopSubWorkWords(on).label,
    "Stop this part of the task",
    "Stop background subtask",
  ],
  // Outside the rows.
  [
    "Ask first's description",
    (on) =>
      modeOptions(on).find((option) => option.value === "ask_first")
        ?.description,
    "Asks before every edit or outside action. Reading, research and notes in its own workspace run without asking.",
    "Asks before every edit or outside action. Work that stays in its sandbox runs.",
  ],
  [
    "the limit on running work",
    (on) => backendToastCopy("sandbox_limit_reached", on).title,
    "Too many tasks are running",
    "Couldn't start a sandbox",
  ],
  [
    "the computer that did not start",
    (on) => desktopStartFailure(new Error("boom"), on),
    "The computer did not start. Try again in a moment.",
    "The sandbox did not come up. Try again in a moment.",
  ],
];

describe("With tasks on, the chat's tool rows name the outcome", () => {
  it.each(TABLE)("%s", (_what, words, tasksOn) => {
    const text = words(true);
    expect(text).toBe(tasksOn);
    expect(text).not.toMatch(TOOL_WORDS);
    expect(text).not.toMatch(A_UUID);
    expect(text).not.toContain("run_capability");
  });

  it("names a part of the task's card by what happened to it", () => {
    for (const heading of [
      subWorkHeading("start", "background"),
      subWorkHeading("start", "done"),
      subWorkHeading("result", "still-running"),
      subWorkHeading("result", "done"),
    ]) {
      expect(heading).not.toMatch(TOOL_WORDS);
    }
    expect(subWorkHeading("start", "background")).toBe(
      "Started a part of the task in the background",
    );
    expect(subWorkHeading("start", "done")).toBe("Finished a part of the task");
    expect(subWorkHeading("result", "still-running")).toBe(
      "A part of the task is still running",
    );
    expect(subWorkHeading("result", "done")).toBe(
      "A part of the task came back",
    );
  });
});

describe("With tasks off, every line reads as it does today", () => {
  it.each(TABLE)("%s", (_what, words, _tasksOn, today) => {
    expect(words(false)).toBe(today);
  });

  it("a server's refusal to start the computer is shown as the server said it", () => {
    const refused = new ApiError(
      "Five computers at once is the most.",
      429,
      {},
    );
    expect(desktopStartFailure(refused, true)).toBe(
      "Five computers at once is the most.",
    );
    expect(desktopStartFailure(refused, false)).toBe(
      "Five computers at once is the most.",
    );
  });
});
