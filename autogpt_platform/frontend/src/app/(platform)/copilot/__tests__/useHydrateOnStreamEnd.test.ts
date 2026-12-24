import { cleanup, renderHook } from "@testing-library/react";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveInterruptedMessage } from "../helpers";
import { convertChatSessionMessagesToUiMessages } from "../helpers/convertChatSessionToUiMessages";
import {
  _resetInterruptedToastLedgerForTests,
  useHydrateOnStreamEnd,
} from "../useHydrateOnStreamEnd";
import { CANCELLED_MARKER, sdkStopStream } from "../useCopilotStop";

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: vi.fn(),
}));

type Messages = UIMessage<unknown, UIDataTypes, UITools>[];

const SESSION_ID = "session-1";

function seqMessage(seq: number): UIMessage<unknown, UIDataTypes, UITools> {
  return {
    id: `${SESSION_ID}-seq-${seq}`,
    role: seq % 2 === 0 ? "assistant" : "user",
    parts: [{ type: "text", text: `message ${seq}`, state: "done" }],
  };
}

function range(start: number, end: number): Messages {
  const out: Messages = [];
  for (let seq = start; seq <= end; seq++) out.push(seqMessage(seq));
  return out;
}

function seqOf(message: UIMessage): number {
  const match = /-seq-(\d+)$/.exec(message.id);
  return match ? Number(match[1]) : NaN;
}

/**
 * Drive the hook through a stream-end force-hydrate and capture the result
 * `setMessages` produces. `prev` is the in-memory AI-SDK state at the moment
 * the force-hydrate applies; `staleWindow`/`freshWindow` are the two distinct
 * `hydratedMessages` references React Query swaps in (stale = pre-turn, fresh
 * = the post-turn refetch).
 */
function runForceHydrate({
  prev,
  staleWindow,
  freshWindow,
  statuses = ["ready"],
}: {
  prev: Messages;
  staleWindow: Messages;
  freshWindow: Messages;
  /** What the chat passes through after streaming, before the refetch lands. */
  statuses?: Parameters<typeof useHydrateOnStreamEnd>[0]["status"][];
}): Messages | null {
  let captured: Messages | null = null;
  const setMessages = vi.fn(
    (updater: Messages | ((p: Messages) => Messages)) => {
      captured = typeof updater === "function" ? updater(prev) : updater;
    },
  );

  type Props = Parameters<typeof useHydrateOnStreamEnd>[0];
  const baseProps = {
    sessionId: SESSION_ID,
    isReconnectScheduled: false,
    hasActiveStream: false,
    isFinishProbing: false,
    setMessages,
  };

  const { rerender } = renderHook<void, Props>(
    (props) => useHydrateOnStreamEnd(props),
    {
      initialProps: {
        ...baseProps,
        status: "streaming",
        hydratedMessages: staleWindow,
      },
    },
  );

  // Stream ends → arms force-hydrate, snapshots the stale (pre-turn) window.
  for (const status of statuses) {
    rerender({
      ...baseProps,
      status,
      hydratedMessages: staleWindow,
    } satisfies Props);
  }

  // React Query swaps in the fresh post-turn window → force-hydrate applies.
  rerender({
    ...baseProps,
    status: statuses[statuses.length - 1],
    hydratedMessages: freshWindow,
  } satisfies Props);

  return captured;
}

/** A row as the session endpoint returns it. */
interface StoredRow {
  sequence: number;
  role: "user" | "assistant" | "reasoning" | "tool";
  content: string;
  tool_calls?: unknown[];
  tool_call_id?: string;
}

function chatRows(start: number, end: number): StoredRow[] {
  const rows: StoredRow[] = [];
  for (let sequence = start; sequence <= end; sequence++) {
    const role = (sequence - start) % 2 === 0 ? "user" : "assistant";
    rows.push({ sequence, role, content: `message ${sequence}` });
  }
  return rows;
}

function toolCall(id: string, name: string) {
  return { id, type: "function", function: { name, arguments: "{}" } };
}

/**
 * One-row bubbles, but for the turn of rows 51-57: its reasoning, steps and
 * answer draw one bubble, named after its last row. Both steps say the same
 * thing, as tool steps often do.
 */
const STORED_ROWS: StoredRow[] = [
  ...chatRows(1, 50),
  { sequence: 51, role: "user", content: "Is last night's run healthy?" },
  { sequence: 52, role: "reasoning", content: "Logs first, then output." },
  {
    sequence: 53,
    role: "assistant",
    content: "Let me look.",
    tool_calls: [toolCall("call-logs", "read_logs")],
  },
  {
    sequence: 54,
    role: "tool",
    tool_call_id: "call-logs",
    content: '{"errors":0}',
  },
  {
    sequence: 55,
    role: "assistant",
    content: "Let me look.",
    tool_calls: [toolCall("call-rows", "count_rows")],
  },
  {
    sequence: 56,
    role: "tool",
    tool_call_id: "call-rows",
    content: '{"rows":120}',
  },
  {
    sequence: 57,
    role: "assistant",
    content: "Healthy: no errors, 120 rows written.",
  },
  ...chatRows(58, 103),
];

function checkRows(start: number, end: number): StoredRow[] {
  const rows: StoredRow[] = [];
  for (let sequence = start; sequence < end; sequence += 2) {
    const id = `call-${sequence}`;
    rows.push(
      {
        sequence,
        role: "assistant",
        content: "Checking the next one.",
        tool_calls: [toolCall(id, "check_workflow")],
      },
      {
        sequence: sequence + 1,
        role: "tool",
        tool_call_id: id,
        content: '{"ok":true}',
      },
    );
  }
  return rows;
}

/**
 * A turn longer than the 50-row window: 39 checks that all say the same
 * thing, then the answer, in rows 12-90. It draws one bubble, named after its
 * last row, so its id moves on as the turn adds rows.
 */
const LONG_TURN_ROWS: StoredRow[] = [
  ...chatRows(1, 10),
  { sequence: 11, role: "user", content: "Check every workflow." },
  ...checkRows(12, 89),
  { sequence: 90, role: "assistant", content: "All 39 workflows pass." },
];

function taskList(status: string) {
  return JSON.stringify({
    type: "todo_write",
    todos: [{ content: "Tag the release", status }],
  });
}

/**
 * The turn of rows 3-7 ends with its task list's final update, saved without
 * the call that made it. That result joins the answer's bubble, which keeps
 * the answer's id. Rows 8-9 are a later turn.
 */
const ORPHAN_TASK_LIST_ROWS: StoredRow[] = [
  ...chatRows(1, 2),
  { sequence: 3, role: "user", content: "Ship the release." },
  {
    sequence: 4,
    role: "assistant",
    content: "On it.",
    tool_calls: [toolCall("todo-1", "TodoWrite")],
  },
  {
    sequence: 5,
    role: "tool",
    tool_call_id: "todo-1",
    content: taskList("in_progress"),
  },
  { sequence: 6, role: "assistant", content: "Shipped." },
  {
    sequence: 7,
    role: "tool",
    tool_call_id: "todo-2",
    content: taskList("completed"),
  },
  { sequence: 8, role: "user", content: "Thanks!" },
  { sequence: 9, role: "assistant", content: "Anytime." },
];

/**
 * The turn of rows 3-5 was cut off mid-step: row 4's call never got its
 * answer. Rows 6-7 are a later turn.
 */
const CUT_OFF_ROWS: StoredRow[] = [
  ...chatRows(1, 2),
  { sequence: 3, role: "user", content: "Check the logs." },
  {
    sequence: 4,
    role: "assistant",
    content: "Reading them.",
    tool_calls: [toolCall("call-logs", "read_logs")],
  },
  { sequence: 5, role: "assistant", content: "Still reading." },
  { sequence: 6, role: "user", content: "Any news?" },
  { sequence: 7, role: "assistant", content: "All clear." },
];

/**
 * What the chat draws for the stored rows `from` to `to`; while a turn still
 * runs (`isComplete` false), a call with no answer yet draws as running.
 */
function hydrate(
  from: number,
  to: number,
  stored = STORED_ROWS,
  isComplete = true,
): Messages {
  const rows = stored.filter(
    ({ sequence }) => sequence >= from && sequence <= to,
  );
  return convertChatSessionMessagesToUiMessages(SESSION_ID, rows, {
    isComplete,
  }).messages;
}

describe("useHydrateOnStreamEnd — sliding-window history retention (SECRT-2424)", () => {
  it.each(["Hello [1] world", "Goodbye", ""])(
    "reconciles the streamed preview with rewritten provider text: %j",
    (finalText) => {
      const preview: Messages = [
        seqMessage(1),
        {
          id: "live-assistant",
          role: "assistant",
          parts: [{ type: "text", text: "Hello world", state: "done" }],
        },
      ];
      const canonical: Messages = [
        seqMessage(1),
        {
          id: `${SESSION_ID}-seq-2`,
          role: "assistant",
          parts: [{ type: "text", text: finalText, state: "done" }],
        },
      ];
      expect(
        runForceHydrate({
          prev: preview,
          staleWindow: [seqMessage(1)],
          freshWindow: canonical,
        }),
      ).toEqual(canonical);
    },
  );

  afterEach(() => {
    _resetInterruptedToastLedgerForTests();
    cleanup();
  });

  it("keeps middle messages when the tail window slides past loaded history", () => {
    // Before the turn, memory holds seq 51-102 (the prior window plus the
    // turn that just streamed). The refetched window only covers seq 53-102,
    // so a blind replace would drop seq 51 and 52 into a hole between the
    // recent window and any older `pagedMessages`.
    const prev = range(51, 102);
    const freshWindow = range(53, 102);

    const result = runForceHydrate({
      prev,
      staleWindow: range(51, 100),
      freshWindow,
    });

    expect(result).not.toBeNull();
    const seqs = result!.map(seqOf);
    // No hole: 51 and 52 survive, contiguous through 102.
    expect(seqs).toEqual(range(51, 102).map(seqOf));
    expect(seqs).toContain(51);
    expect(seqs).toContain(52);
  });

  it("retains all older messages when the window omits the start of a grown session", () => {
    // Session grew from <50 to 60 messages with no scroll-back: the window
    // is seq 11-60, but memory still holds seq 1-60. seq 1-10 must survive.
    const result = runForceHydrate({
      prev: range(1, 60),
      staleWindow: range(1, 50),
      freshWindow: range(11, 60),
    });

    expect(result).not.toBeNull();
    expect(result!.map(seqOf)).toEqual(range(1, 60).map(seqOf));
  });

  it("replaces with the window unchanged when nothing older is retained", () => {
    // Memory and the fresh window cover the same range — no older tail to
    // keep, so the canonical window wins outright (no duplicates).
    const freshWindow = range(53, 102);
    const result = runForceHydrate({
      prev: range(53, 102),
      staleWindow: range(53, 100),
      freshWindow,
    });

    expect(result).not.toBeNull();
    expect(result!.map(seqOf)).toEqual(freshWindow.map(seqOf));
  });

  it("retains all of prev when the window shares no sequence with memory", () => {
    // Pathological no-overlap: every in-memory message is older than the whole
    // refetched window (the leading run is the entire array). All of prev must
    // survive, prepended to the disjoint window.
    const prev = range(1, 40);
    const freshWindow = range(60, 102);
    const result = runForceHydrate({
      prev,
      staleWindow: range(60, 100),
      freshWindow,
    });

    expect(result).not.toBeNull();
    expect(result!.map(seqOf)).toEqual([
      ...range(1, 40).map(seqOf),
      ...freshWindow.map(seqOf),
    ]);
  });

  it("keeps the start of a turn the refetched window cuts off", () => {
    // The screen drew the latest 50 rows (52-101), then this tab streamed
    // rows 102-103. The refetched window, rows 54-103, starts partway through
    // the turn of rows 51-57, whose bubble keeps its id.
    const streamed: Messages = [
      {
        id: "live-user",
        role: "user",
        parts: [{ type: "text", text: "message 102" }],
      },
      {
        id: "live-answer",
        role: "assistant",
        parts: [{ type: "text", text: "message 103", state: "done" }],
      },
    ];

    const result = runForceHydrate({
      prev: [...hydrate(52, 101), ...streamed],
      staleWindow: hydrate(52, 101),
      freshWindow: hydrate(54, 103),
    });

    expect(result).toEqual(hydrate(52, 103));
  });

  it("keeps a step from before the window that Stop closed", () => {
    // While a turn ran, the screen drew rows 1-5 with row 4's call still
    // open. This tab asked again and stopped the answer, which closes every
    // open step. The refetched window starts at row 5, inside rows 4-5.
    let shown: Messages = [
      ...hydrate(1, 5, CUT_OFF_ROWS, false),
      {
        id: "live-prompt",
        role: "user",
        parts: [{ type: "text", text: "Any news?" }],
      },
      {
        id: "live-answer",
        role: "assistant",
        parts: [{ type: "text", text: "Half an answer", state: "done" }],
      },
    ];
    sdkStopStream(
      () => {},
      (stop) => {
        shown = stop(shown) as Messages;
      },
    )();

    const result = runForceHydrate({
      prev: shown,
      staleWindow: hydrate(1, 5, CUT_OFF_ROWS, false),
      freshWindow: hydrate(5, 6, CUT_OFF_ROWS),
    });

    expect(result).toEqual([
      ...shown.slice(0, 4),
      ...hydrate(6, 6, CUT_OFF_ROWS),
      shown[5],
    ]);
  });
});

describe("useHydrateOnStreamEnd — continuation-turn flash guard", () => {
  type Props = Parameters<typeof useHydrateOnStreamEnd>[0];

  afterEach(() => {
    _resetInterruptedToastLedgerForTests();
    cleanup();
  });

  function makeCapturingSetMessages(prev: Messages) {
    const captured: { current: Messages | null } = { current: null };
    const setMessages = vi.fn(
      (updater: Messages | ((p: Messages) => Messages)) => {
        captured.current =
          typeof updater === "function" ? updater(prev) : updater;
      },
    );
    return { setMessages, captured };
  }

  function setup({ prev = [] as Messages } = {}) {
    const { setMessages, captured } = makeCapturingSetMessages(prev);
    const baseProps = {
      sessionId: SESSION_ID,
      isReconnectScheduled: false,
      hasActiveStream: false,
      isFinishProbing: false,
      setMessages,
    };
    const hook = renderHook<void, Props>(
      (props) => useHydrateOnStreamEnd(props),
      {
        initialProps: {
          ...baseProps,
          status: "streaming",
          hydratedMessages: range(51, 100),
        },
      },
    );
    // Stream ends → arms the force-hydrate against the stale pre-turn window.
    hook.rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(51, 100),
    } satisfies Props);
    return { ...hook, baseProps, setMessages, captured };
  }

  it("defers the force-hydrate while the post-finish probe is in flight", () => {
    const { rerender, baseProps, setMessages, captured } = setup();

    // Fresh post-turn window lands while `handleFinish` is still probing for
    // a continuation turn — the replace must NOT apply (it would swap every
    // message id, remount the list and flash the panel).
    rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(53, 102),
      isFinishProbing: true,
    } satisfies Props);
    expect(setMessages).not.toHaveBeenCalled();

    // Probe settles with no continuation → the replace lands.
    rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(53, 102),
      isFinishProbing: false,
    } satisfies Props);
    expect(setMessages).toHaveBeenCalledTimes(1);
    expect(captured.current!.map(seqOf)).toEqual(range(53, 102).map(seqOf));
  });

  it("holds the force-hydrate while the backend still has an active stream", () => {
    const { rerender, baseProps, setMessages, captured } = setup();

    // Refetched session data shows a continuation turn already live — the
    // resume flow takes over, so the replace must wait.
    rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(53, 102),
      hasActiveStream: true,
    } satisfies Props);
    expect(setMessages).not.toHaveBeenCalled();

    // Backend goes idle → the replace lands.
    rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(53, 102),
      hasActiveStream: false,
    } satisfies Props);
    expect(setMessages).toHaveBeenCalledTimes(1);
    expect(captured.current!.map(seqOf)).toEqual(range(53, 102).map(seqOf));
  });

  it("stays held through the probe → reconnect handoff", () => {
    const { rerender, baseProps, setMessages } = setup();

    // The real continuation flow: the probe is in flight...
    rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(53, 102),
      isFinishProbing: true,
    } satisfies Props);
    // ...then the probe finds an active stream and schedules the reconnect —
    // `isFinishProbing` flips false while `hasActiveStream` is now true. The
    // replace must stay held by the second gate.
    rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(53, 102),
      isFinishProbing: false,
      hasActiveStream: true,
    } satisfies Props);
    expect(setMessages).not.toHaveBeenCalled();

    // Continuation turn ends, backend idle → the replace finally lands.
    rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(53, 102),
      hasActiveStream: false,
    } satisfies Props);
    expect(setMessages).toHaveBeenCalledTimes(1);
  });

  it("retains older in-memory history when the deferred replace lands", () => {
    // Memory holds seq 1-60; the fresh window covers seq 53-102. The delayed
    // replace must still prepend the older in-memory run (seq 1-52) instead
    // of tearing a hole into scrolled-back history.
    const { rerender, baseProps, setMessages, captured } = setup({
      prev: range(1, 60),
    });

    rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(53, 102),
      isFinishProbing: true,
    } satisfies Props);
    expect(setMessages).not.toHaveBeenCalled();

    rerender({
      ...baseProps,
      status: "ready",
      hydratedMessages: range(53, 102),
      isFinishProbing: false,
    } satisfies Props);
    expect(setMessages).toHaveBeenCalledTimes(1);
    expect(captured.current!.map(seqOf)).toEqual(range(1, 102).map(seqOf));
  });

  it("still applies length-gated top-ups while a stream is active (session restore)", () => {
    // Reopening a session with an active backend stream relies on the top-up
    // branch to render history before the resume replay starts — only the
    // force-hydrate path is gated on `hasActiveStream`.
    const { setMessages, captured } = makeCapturingSetMessages([]);
    renderHook(() =>
      useHydrateOnStreamEnd({
        sessionId: SESSION_ID,
        status: "ready",
        hydratedMessages: range(1, 10),
        isReconnectScheduled: false,
        hasActiveStream: true,
        isFinishProbing: false,
        setMessages,
      }),
    );
    expect(setMessages).toHaveBeenCalledTimes(1);
    expect(captured.current!.map(seqOf)).toEqual(range(1, 10).map(seqOf));
  });
});

describe("useHydrateOnStreamEnd — a turn the user stopped", () => {
  afterEach(() => {
    _resetInterruptedToastLedgerForTests();
    cleanup();
  });

  function stoppedAssistant(): UIMessage<unknown, UIDataTypes, UITools> {
    return {
      id: "live-assistant",
      role: "assistant",
      parts: [
        { type: "text", text: "Half an answer", state: "done" },
        { type: "text", text: CANCELLED_MARKER, state: "done" },
      ],
    };
  }

  it("keeps the partial and its marker when the refetch has no reply for the turn", () => {
    const result = runForceHydrate({
      prev: [seqMessage(1), stoppedAssistant()],
      staleWindow: [],
      freshWindow: [seqMessage(1)],
    });

    expect(result).toEqual([seqMessage(1), stoppedAssistant()]);
  });

  it("defers to the database once it carries the stopped turn", () => {
    const persisted: Messages = [
      seqMessage(1),
      {
        id: `${SESSION_ID}-seq-2`,
        role: "assistant",
        parts: [
          {
            type: "text",
            text: `Half an answer ${CANCELLED_MARKER}`,
            state: "done",
          },
        ],
      },
    ];

    expect(
      runForceHydrate({
        prev: [seqMessage(1), stoppedAssistant()],
        staleWindow: [],
        freshWindow: persisted,
      }),
    ).toEqual(persisted);
  });
});

describe("useHydrateOnStreamEnd — a send the backend has not written yet", () => {
  afterEach(() => {
    _resetInterruptedToastLedgerForTests();
    cleanup();
  });

  function row(
    seq: number,
    role: "user" | "assistant",
    text: string,
  ): UIMessage<unknown, UIDataTypes, UITools> {
    return {
      id: `${SESSION_ID}-seq-${seq}`,
      role,
      parts: [{ type: "text", text, state: "done" }],
    };
  }

  it('keeps a second "yes" that the earlier "yes" row does not account for', () => {
    const answered = [row(1, "user", "yes"), row(2, "assistant", "Booked.")];
    const queued: UIMessage<unknown, UIDataTypes, UITools> = {
      id: "local-send",
      role: "user",
      parts: [{ type: "text", text: "yes" }],
    };

    const result = runForceHydrate({
      prev: [...answered, queued],
      staleWindow: [row(1, "user", "yes")],
      freshWindow: answered,
    });

    expect(result).toEqual([...answered, queued]);
  });

  function local(
    id: string,
    role: "user" | "assistant",
    text: string,
  ): UIMessage<unknown, UIDataTypes, UITools> {
    return { id, role, parts: [{ type: "text", text }] };
  }

  it("keeps a prompt whose row lies before the refetched window above it", () => {
    // A long turn pushed the prompt's row out of the latest-rows window, so
    // no row there accounts for it.
    const planned = [
      row(1, "user", "Plan it"),
      row(2, "assistant", "Planned."),
    ];
    const prompt = local("local-prompt", "user", "Build it");

    expect(
      runForceHydrate({
        prev: [...planned, prompt, local("live-answer", "assistant", "Built.")],
        staleWindow: [],
        freshWindow: range(60, 70),
      }),
    ).toEqual([...planned, prompt, ...range(60, 70)]);
  });

  it.each([
    {
      name: "a first send refused before it was saved, then retried",
      prev: [
        local("refused", "user", "yes"),
        local("retried", "user", "yes"),
        local("live-answer", "assistant", "Booked."),
      ],
      // A session's first row is sequence 0.
      fresh: [row(0, "user", "yes"), row(1, "assistant", "Booked.")],
      expected: [row(0, "user", "yes"), row(1, "assistant", "Booked.")],
    },
    {
      name: "a send whose stream failed",
      prev: [row(0, "user", "Plan it"), local("refused", "user", "Build it")],
      fresh: [row(0, "user", "Plan it")],
      expected: [row(0, "user", "Plan it")],
      statuses: ["error" as const],
    },
    {
      name: "a refused send once its retry has ended cleanly",
      prev: [
        row(0, "user", "Plan it"),
        row(1, "assistant", "Planned."),
        local("refused", "user", "yes"),
        local("retried", "user", "yes"),
        local("live-answer", "assistant", "Booked."),
      ],
      fresh: [
        row(0, "user", "Plan it"),
        row(1, "assistant", "Planned."),
        row(2, "user", "yes"),
        row(3, "assistant", "Booked."),
      ],
      expected: [
        row(0, "user", "Plan it"),
        row(1, "assistant", "Planned."),
        row(2, "user", "yes"),
        row(3, "assistant", "Booked."),
      ],
      statuses: [
        "error" as const,
        "submitted" as const,
        "streaming" as const,
        "ready" as const,
      ],
    },
  ])("does not keep $name", ({ prev, fresh, expected, statuses }) => {
    expect(
      runForceHydrate({ prev, staleWindow: [], freshWindow: fresh, statuses }),
    ).toEqual(expected);
  });

  it("leaves a promoted bubble's row to it, not to a later bubble with the same text", () => {
    const promoted = local("promoted-midturn-1", "user", "yes");
    const queued = local("local-send", "user", "yes");
    const stored = [
      row(1, "user", "Book both"),
      row(2, "user", "yes"),
      row(3, "assistant", "Booked."),
    ];

    const result = runForceHydrate({
      prev: [row(1, "user", "Book both"), promoted, queued],
      staleWindow: [],
      freshWindow: stored,
    });

    expect(result).toEqual([...stored, queued]);
  });

  it("gives a promoted bubble its own later row, not an earlier one with the same text", () => {
    const answered = [row(0, "user", "yes"), row(1, "assistant", "Booked.")];
    const promoted = local("promoted-midturn-1", "user", "yes");
    const queued = local("local-send", "user", "yes");
    const stored = [...answered, row(2, "user", "yes")];

    const result = runForceHydrate({
      prev: [...answered, promoted, queued],
      staleWindow: [],
      freshWindow: stored,
    });

    expect(result).toEqual([...stored, queued]);
  });
});

describe("useHydrateOnStreamEnd — rows saved in another tab", () => {
  afterEach(() => {
    _resetInterruptedToastLedgerForTests();
    cleanup();
  });

  function row(
    seq: number,
    role: "user" | "assistant",
    text: string,
  ): UIMessage<unknown, UIDataTypes, UITools> {
    return {
      id: `${SESSION_ID}-seq-${seq}`,
      role,
      parts: [{ type: "text", text, state: "done" }],
    };
  }

  function local(
    id: string,
    role: "user" | "assistant",
    text: string,
  ): UIMessage<unknown, UIDataTypes, UITools> {
    return { id, role, parts: [{ type: "text", text }] };
  }

  /** What an idle tab shows after a refetch it did not stream itself. */
  function applyIdleRefetch(prev: Messages, fresh: Messages): Messages | null {
    let captured: Messages | null = null;
    const setMessages = vi.fn(
      (updater: Messages | ((p: Messages) => Messages)) => {
        captured = typeof updater === "function" ? updater(prev) : updater;
      },
    );
    renderHook(() =>
      useHydrateOnStreamEnd({
        sessionId: SESSION_ID,
        status: "ready",
        hydratedMessages: fresh,
        isReconnectScheduled: false,
        hasActiveStream: false,
        isFinishProbing: false,
        setMessages,
      }),
    );
    return captured;
  }

  /** What an idle tab shows after each refetch in turn, from an empty chat. */
  function applyIdleRefetches(...windows: Messages[]): Messages {
    let shown: Messages = [];
    const setMessages = vi.fn(
      (updater: Messages | ((p: Messages) => Messages)) => {
        shown = typeof updater === "function" ? updater(shown) : updater;
      },
    );
    type Props = Parameters<typeof useHydrateOnStreamEnd>[0];
    function props(hydratedMessages: Messages): Props {
      return {
        sessionId: SESSION_ID,
        status: "ready",
        hydratedMessages,
        isReconnectScheduled: false,
        hasActiveStream: false,
        isFinishProbing: false,
        setMessages,
      };
    }
    const [first, ...later] = windows;
    const { rerender } = renderHook<void, Props>(
      (current) => useHydrateOnStreamEnd(current),
      { initialProps: props(first) },
    );
    for (const window of later) rerender(props(window));
    return shown;
  }

  it("takes a window that slid forward without growing", () => {
    // The screen holds the latest 50 rows (51-100). Another tab's turn saved
    // rows 101-102, so the refetched window is 53-102: newer, not longer.
    const result = applyIdleRefetch(range(51, 100), range(53, 102));

    expect(result!.map(seqOf)).toEqual(range(51, 102).map(seqOf));
  });

  it("keeps the start of a turn the slid window cuts off", () => {
    // Another tab saved rows 102-103, so the latest 50 rows now start at row
    // 54, partway through the turn of rows 51-57. Its bubble is named after
    // its last row, so the window's copy has the screen's id.
    expect(applyIdleRefetch(hydrate(1, 101), hydrate(54, 103))).toEqual(
      hydrate(1, 103),
    );
  });

  it("shows a turn longer than the window once when another tab adds to it", () => {
    // The screen drew the latest 50 rows, 20-69, all of them one turn. That
    // turn has since saved rows 70-90 in another tab, so the latest rows are
    // 40-90 (41 answers 40's call): the same turn, named after a later row.
    expect(
      applyIdleRefetch(
        hydrate(20, 69, LONG_TURN_ROWS),
        hydrate(40, 90, LONG_TURN_ROWS),
      ),
    ).toEqual(hydrate(20, 90, LONG_TURN_ROWS));
  });

  it("keeps a send not written yet below a turn that fills the window", () => {
    const unsent = local("local-send", "user", "Skip the archived ones.");

    expect(
      applyIdleRefetch(
        [...hydrate(20, 69, LONG_TURN_ROWS), unsent],
        hydrate(40, 90, LONG_TURN_ROWS),
      ),
    ).toEqual([...hydrate(20, 90, LONG_TURN_ROWS), unsent]);
  });

  it("takes a task-list update saved after the answer it follows", () => {
    // The update was saved without the call that made it, after the screen
    // drew the answer, so it joins the answer's bubble under the same id.
    expect(
      applyIdleRefetch(
        hydrate(1, 6, ORPHAN_TASK_LIST_ROWS),
        hydrate(1, 7, ORPHAN_TASK_LIST_ROWS),
      ),
    ).toEqual(hydrate(1, 7, ORPHAN_TASK_LIST_ROWS));
  });

  it("shows a task-list update once when the slid window starts on its row", () => {
    // Another tab's turn slid the latest rows to start at row 7, the update
    // the screen's turn bubble ends with. The window's copy names the turn
    // after that row, as a reload of it does.
    const shown = hydrate(1, 7, ORPHAN_TASK_LIST_ROWS);
    const fresh = hydrate(7, 9, ORPHAN_TASK_LIST_ROWS);
    const turn = shown[shown.length - 1];

    expect(applyIdleRefetch(shown, fresh)).toEqual([
      ...shown.slice(0, -1),
      { ...turn, id: fresh[0].id },
      ...fresh.slice(1),
    ]);
  });

  it("keeps a step from before the window that an interrupted turn closed", () => {
    // The screen closed the cut-off turn's open step. Another tab's turn then
    // slid the latest rows to start at row 5, inside that turn's rows 4-5.
    const cutOff = hydrate(1, 5, CUT_OFF_ROWS, false);
    const closed = resolveInterruptedMessage(cutOff);
    const turn = closed[closed.length - 1];

    expect(applyIdleRefetches(cutOff, hydrate(5, 7, CUT_OFF_ROWS))).toEqual([
      ...closed.slice(0, -1),
      // The notice that the turn stopped goes: later rows follow it now.
      { ...turn, parts: turn.parts.slice(0, -1) },
      ...hydrate(6, 7, CUT_OFF_ROWS),
    ]);
  });

  it("keeps a send not written yet above a window that slid past it", () => {
    // Another tab's turn slid the latest rows past where the send's row
    // would be, and none of them is it, so it stays where it is.
    const shown = [row(1, "user", "Plan it"), row(2, "assistant", "Planned.")];
    const unsent = local("local-send", "user", "Ship it");

    expect(applyIdleRefetch([...shown, unsent], range(53, 102))).toEqual([
      ...shown,
      unsent,
      ...range(53, 102),
    ]);
  });

  it("keeps a follow-up sent behind a stopped answer when the window slides past both", () => {
    // This tab stopped its answer to row 3, then sent a follow-up the backend
    // writes only once the stopped turn has torn down. Another tab's turns
    // then slid the latest rows to 58-103, past both, and none of them is the
    // follow-up, so it goes just before them.
    let shown: Messages = [
      ...hydrate(1, 3),
      local("live-answer", "assistant", "Half an answer"),
    ];
    sdkStopStream(
      () => {},
      (stop) => {
        shown = stop(shown) as Messages;
      },
    )();
    const followUp = local("local-send", "user", "Use the staging cluster");

    expect(applyIdleRefetch([...shown, followUp], hydrate(58, 103))).toEqual([
      ...hydrate(1, 3),
      followUp,
      ...hydrate(58, 103),
    ]);
  });

  it("keeps the screen when the refetch holds nothing newer", () => {
    const shown = range(51, 102);

    expect(applyIdleRefetch(shown, range(51, 100))).toBe(shown);
  });

  it("keeps a send the backend has not written yet below the new rows", () => {
    const shown = [row(1, "user", "Plan it"), row(2, "assistant", "Planned.")];
    const unsent = local("local-send", "user", "Ship it");
    const fresh = [
      ...shown,
      row(3, "user", "From the other tab"),
      row(4, "assistant", "Answered there."),
    ];

    expect(applyIdleRefetch([...shown, unsent], fresh)).toEqual([
      ...fresh,
      unsent,
    ]);
  });

  it.each([
    {
      name: "a stopped answer",
      shown: [
        row(1, "user", "Plan it"),
        local("live-assistant", "assistant", `Half ${CANCELLED_MARKER}`),
      ],
      fresh: [row(1, "user", "Plan it"), row(3, "user", "From the other tab")],
    },
    {
      name: "a stored stopped answer a second time",
      shown: [
        row(1, "user", "Plan it"),
        row(2, "assistant", `Half ${CANCELLED_MARKER}`),
      ],
      fresh: [
        row(1, "user", "Plan it"),
        row(2, "assistant", `Half ${CANCELLED_MARKER}`),
        row(3, "user", "From the other tab"),
      ],
    },
  ])("does not put $name after rows saved later", ({ shown, fresh }) => {
    expect(applyIdleRefetch(shown, fresh)).toEqual(fresh);
  });
});
