import { expect, type Page, type Request } from "@playwright/test";
import { withJourneyDatabase } from "./journey-database";

// The tasks journeys' reads: what the tasks API answers and what the stack's
// database holds. The UI is read in task-card.ts (the chat) and
// home-tasks.ts (Home).

export type TaskStatus =
  | "WORKING"
  | "NEEDS_YOU"
  | "SCHEDULED"
  | "DONE"
  | "STUCK"
  | "CANCELLED";

export interface TaskStep {
  name: string;
  state: "todo" | "doing" | "done" | "failed";
}

export interface Task {
  id: string;
  title: string;
  status: TaskStatus;
  live_status: TaskStatus;
  origin:
    | "TODO_LIST"
    | "SCHEDULE"
    | "WAITING"
    | "HANDOFF"
    | "STARTER"
    | "TRACKED"
    | "FILE";
  expert: { id: string; name: string } | null;
  session_id: string;
  from_session_id: string | null;
  start_message_id: string | null;
  steps: TaskStep[];
  steps_done: number;
  steps_total: number;
  standing: string | null;
  waiting_on: string | null;
  result: {
    summary: string;
    files: { id: string; name: string }[];
    sent: number;
    not_sent: number;
    failed: number;
    unconfirmed: number;
    found?: string;
    points?: string[];
  } | null;
  result_lead?: string | null;
  next_step: {
    ask: string;
    button: string;
    title: string;
    cron: string | null;
    state: "offered" | "accepted" | "declined";
  } | null;
  approvals: { review_id: string; tool: string; state: string | null }[];
  seen: boolean;
  next_run_at: string | null;
  start_text: string | null;
  finished_at: string | null;
}

export interface TaskEvent {
  id: string;
  kind: string;
  level: number | null;
  data: Record<string, unknown>;
  created_at: string;
}

export interface HomeCard {
  id: string;
  kind: string;
  task: Task;
  ask: string;
  options?: string[];
  approvals: { review_id: string; tool_call_id: string; headline: string }[];
}

export interface HomeFeed {
  cards: HomeCard[];
  team: {
    expert: { id: string; name: string } | null;
    state: string;
    scheduled: number;
    next_run_at: string | null;
    line?: string | null;
  }[];
  summary: { working: number; needs_you?: number; carrying_on?: number };
  in_motion?: Task[];
  finished: Task[];
  finished_this_week?: number;
  scheduled: (Task & { weeks_in_a_row?: number })[];
  tasks_group: string | null;
  /** A quiet day's one idea. */
  idea?: { ask: string } | null;
}

// ── Turning tasks on for one account ───────────────────────────────────

/**
 * Turns `flags` on for the account alone, through the journeys stack's
 * per-account switch (`TEST_ACCOUNT_FLAGS`): an "on" arm of `<flag>-test`.
 * Store it before anything asks whether the flag is on for the account: each
 * backend process keeps an answer, a "no" included, for a minute.
 */
export async function turnOnForAccount(userID: string, flags: string[]) {
  if (flags.length === 0) return;
  await withJourneyDatabase("turning flags on for the account", (db) =>
    db.query(
      `INSERT INTO platform."ExperimentAssignment"
         (id, "userId", "experimentKey", variant, source)
       SELECT gen_random_uuid()::text, $1, flag || '-test', 'on', 'backend'
       FROM unnest($2::text[]) AS flag
       ON CONFLICT ("userId", "experimentKey") DO UPDATE SET variant = 'on'`,
      [userID, flags],
    ),
  );
}

/** The flags the backend serves the signed-in account. */
export async function servedFlags(page: Page) {
  const response = await page.request.get("/api/proxy/api/feature-flags");
  expect(
    response.ok(),
    `GET feature-flags: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  return ((await response.json()) as { flags: Record<string, unknown> }).flags;
}

// ── The tasks API ──────────────────────────────────────────────────────

export async function chatTasks(page: Page, sessionID: string) {
  return getJSON<{ tasks: Task[]; pointers: Task[] }>(
    page,
    `/api/proxy/api/tasks/chat/${sessionID}`,
  );
}

export async function taskDetail(page: Page, taskID: string) {
  return getJSON<Task & { events: TaskEvent[] }>(
    page,
    `/api/proxy/api/tasks/${taskID}`,
  );
}

export async function homeFeed(page: Page) {
  return getJSON<HomeFeed>(page, "/api/proxy/api/tasks/home");
}

/**
 * Waits for the chat's one task to read as `wanted` says, and returns it.
 * The keeper writes after each turn, outside the chat, so the record catches
 * up a moment after the chat settles.
 */
export async function waitForTask(
  page: Page,
  sessionID: string,
  wanted: (task: Task) => boolean,
  what: string,
  timeout = 30_000,
) {
  let found: Task | undefined;
  await expect
    .poll(
      async () => {
        const { tasks } = await chatTasks(page, sessionID);
        found = tasks.find(wanted);
        return found
          ? "found"
          : JSON.stringify(
              tasks.map((t) => [
                t.title,
                t.status,
                t.steps_done,
                t.steps_total,
              ]),
            );
      },
      { message: what, timeout },
    )
    .toBe("found");
  return found as Task;
}

/** A chat with an expert, made as the expert's page makes one, in a mode. */
export async function createChat(
  page: Page,
  options: { expertID?: string; autopilotMode?: "ask_first" | "auto" },
) {
  const response = await page.request.post("/api/proxy/api/chat/sessions", {
    data: {
      ...(options.expertID ? { expert_id: options.expertID } : {}),
      ...(options.autopilotMode
        ? { autopilot_mode: options.autopilotMode }
        : {}),
    },
  });
  expect(
    response.ok(),
    `creating a chat: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  return ((await response.json()) as { id: string }).id;
}

/**
 * Records every request the browser makes to the tasks API. A flag-off
 * journey asserts it stays empty: with tasks off the page asks for none.
 */
export function spyOnTasksRequests(page: Page) {
  const seen: string[] = [];
  const onRequest = (request: Request) => {
    const { pathname } = new URL(request.url());
    if (pathname.startsWith("/api/proxy/api/tasks")) {
      seen.push(`${request.method()} ${pathname}`);
    }
  };
  page.context().on("request", onRequest);
  return seen;
}

// ── The database ───────────────────────────────────────────────────────

/** The user's task rows, oldest first. */
export async function taskRows(userID: string) {
  return withJourneyDatabase("reading the user's tasks", async (db) => {
    const result = await db.query<{
      id: string;
      sessionId: string;
      status: string;
      origin: string;
    }>(
      `SELECT id, "sessionId", status::text AS status, origin::text AS origin
       FROM platform."ExpertTask" WHERE "userId" = $1 ORDER BY "createdAt"`,
      [userID],
    );
    return result.rows;
  });
}

/**
 * Waits until the keeper has read the task's chat to its last saved message:
 * the sign that it has kept the task after the chat's latest turn, for a
 * journey that checks a turn changed nothing the record shows. Returns the
 * task's version then.
 */
export async function waitForKeeper(taskID: string, what: string) {
  let version = -1;
  await expect
    .poll(
      async () =>
        withJourneyDatabase("reading how far the keeper read", async (db) => {
          const result = await db.query<{
            lastSequence: number;
            last: number;
            version: number;
          }>(
            `SELECT t."lastSequence", t.version,
                    (SELECT max(m.sequence) FROM platform."ChatMessage" m
                     WHERE m."sessionId" = t."sessionId") AS last
             FROM platform."ExpertTask" t WHERE t.id = $1`,
            [taskID],
          );
          const row = result.rows[0];
          version = row?.version ?? -1;
          return row ? row.lastSequence >= row.last : "no such task";
        }),
      { message: what, timeout: 30_000 },
    )
    .toBe(true);
  return version;
}

/** The task's write counter: every write the keeper or an action makes
 *  bumps it. */
export async function taskVersion(taskID: string) {
  return withJourneyDatabase("reading the task's version", async (db) => {
    const result = await db.query<{ version: number }>(
      `SELECT version FROM platform."ExpertTask" WHERE id = $1`,
      [taskID],
    );
    return result.rows[0]?.version ?? -1;
  });
}

/** A routine as stored: whose it is, when it fires, whether it is on and
 *  which chat it runs in. */
export async function routineRow(routineID: string) {
  return withJourneyDatabase("reading the routine", async (db) => {
    const result = await db.query<{
      expertId: string | null;
      crons: string[];
      on: boolean;
      sessionMode: string;
      sessionId: string | null;
    }>(
      `SELECT "expertId", crons, "enabledAt" IS NOT NULL AS on,
              "sessionMode"::text AS "sessionMode", "sessionId"
       FROM platform."ExpertRoutine" WHERE id = $1`,
      [routineID],
    );
    return result.rows[0] ?? null;
  });
}

/** The user's stored experiment arms, by key. */
export async function storedArms(userID: string) {
  return withJourneyDatabase("reading the user's arms", async (db) => {
    const result = await db.query<{ experimentKey: string; variant: string }>(
      `SELECT "experimentKey", variant FROM platform."ExperimentAssignment"
       WHERE "userId" = $1 ORDER BY "experimentKey"`,
      [userID],
    );
    return result.rows.map((row) => [row.experimentKey, row.variant]);
  });
}

/** The task's approval links, oldest call first: the parked call's tool and
 *  id, the card's headline and how the person answered it ("waiting",
 *  "approved", "rejected", "failed", ...). They outlive the cards, which an
 *  answer consumes. */
export async function approvalLinks(taskID: string) {
  return withJourneyDatabase("reading the task's approvals", async (db) => {
    const result = await db.query<{
      state: string | null;
      tool: string;
      tool_call_id: string;
      headline: string;
    }>(
      `SELECT state, data->>'tool' AS tool, "toolCallId" AS tool_call_id,
              data->>'headline' AS headline
       FROM platform."ExpertTaskLink"
       WHERE "taskId" = $1 AND kind = 'approval'
       ORDER BY (data->>'sequence')::int, "createdAt"`,
      [taskID],
    );
    return result.rows;
  });
}

/** What the chat's expert was told about its answered cards, oldest first:
 *  the result row the platform writes into the chat for each held call
 *  (backend/copilot/gate/held.py), with the call's id and what came of it
 *  ("approved", "rejected", "expired", ...). */
export async function heldResults(sessionID: string) {
  return withJourneyDatabase("reading the chat's held results", async (db) => {
    const result = await db.query<{
      tool_call_id: string;
      outcome: string;
      content: string;
    }>(
      `SELECT metadata->'held_call'->>'tool_call_id' AS tool_call_id,
              metadata->'held_call'->>'outcome' AS outcome, content
       FROM platform."ChatMessage"
       WHERE "sessionId" = $1 AND role = 'user'
         AND metadata ? 'held_call'
       ORDER BY sequence`,
      [sessionID],
    );
    return result.rows;
  });
}

/** The approval cards the chat parked, oldest first: each review's call,
 *  what it asked and how it was answered. */
export async function chatReviews(sessionID: string) {
  return withJourneyDatabase("reading the chat's reviews", async (db) => {
    const result = await db.query<{
      nodeExecId: string;
      status: string;
      payload: unknown;
    }>(
      `SELECT "nodeExecId", status::text AS status, payload
       FROM platform."PendingHumanReview"
       WHERE "chatSessionId" = $1 ORDER BY "createdAt"`,
      [sessionID],
    );
    return result.rows;
  });
}

async function getJSON<T>(page: Page, path: string): Promise<T> {
  const response = await page.request.get(path);
  expect(
    response.ok(),
    `GET ${path}: ${response.status()} ${await response.text()}`,
  ).toBe(true);
  return (await response.json()) as T;
}
