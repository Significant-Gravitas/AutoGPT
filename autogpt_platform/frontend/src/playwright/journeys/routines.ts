import { setTimeout as sleep } from "node:timers/promises";
import { expect, type Page } from "@playwright/test";
import {
  currentSessionID,
  hasActiveTurn,
  isChatStream,
  savedMessages,
} from "./copilot-chat";
import {
  type Expert,
  hireThroughAPI,
  listTemplates,
  MODEL_TURN_TIMEOUT,
  scheduledExpert,
  waitForSetup,
} from "./experts";
import {
  emailLink,
  QUEUED_EMAIL_TIMEOUT_MS,
  waitForEmails,
} from "./fake-postmark";
import { withJourneyDatabase } from "./journey-database";
import { authHeaders } from "./journey-user";
import {
  expectEachTurnOnce,
  type ModelScript,
  readJournal,
  scriptedRun,
} from "./scripted-model";
import setupScript from "./model-scripts/routine-setup.json";

// The routines journey's steps. A routine is set up the way an owner sets one
// up: in its expert's chat, where the expert's `schedule_routine` tool switches
// it on. It runs every minute, so a run lands within a minute of the step
// that waits for it.

const SETUP: ModelScript = setupScript;

// Up to a minute to the next fire, then a turn that starts a Claude Agent SDK
// session, which is slow on CI.
const FIRE_TIMEOUT = 150_000;
// Three runs, a minute apart, the first up to a minute away.
const PAUSE_TIMEOUT = 4 * 60_000 + FIRE_TIMEOUT - 60_000;
// How long past a minute a run that fired at it is still looked for: the
// scheduler reads the routine, checks the owner may run it, and admits the
// turn within moments. Generous for a loaded CI runner.
const START_SLACK = 20_000;
// How long a waiter listens for the request or response an action sends.
export const REQUEST_TIMEOUT = 30_000;
// How long a test's teardown spends deleting its routines' jobs, retries and
// all.
const DELETE_BUDGET = 30_000;

/** A scheduled chat job, as the Scheduled page lists it. */
interface Followup {
  id: string;
  message: string;
  cron: string | null;
  routine_id: string | null;
  session_id: string | null;
  expert_id: string | null;
  next_run_time: string | null;
}

/** A routine's row, read from the stack's database: no route lists them. */
export interface Routine {
  id: string;
  title: string;
  enabled: boolean;
  scheduleIDs: string[];
  /** The thread its first run made, which every later run continues. */
  sessionID: string | null;
}

/** What a routine's failing runs have in common, as the platform counts it. */
interface Streak {
  failureKey: string;
  failureKind: string;
  provider: string | null;
  failures: number;
  told: boolean;
  paused: boolean;
}

/** A routine's paused alert: what the owner's email comes from. */
interface Alert {
  status: string;
  sent: boolean;
}

/** A chat's turn, as the dispatcher records it on the chat's row. */
interface ThreadTurn {
  /** `idle` with no turn in flight. `queued` or `running` from a turn's
   * admission, before the dispatcher stamps it and before it streams, until
   * its slot is released, which comes after its reply is saved. */
  status: string;
  /** The turn last stamped on the chat: cleared when the next is admitted,
   * and set again as that one is dispatched. */
  turn: string | null;
}

/** Hires the roster's expert through the API and waits for its setup. */
export async function hireExpert(page: Page) {
  const template = scheduledExpert(await listTemplates(page));
  const expert = await hireThroughAPI(page, template.id);
  return waitForSetup(page, expert.id);
}

/**
 * Asks the expert, in its chat, for a routine that runs every minute, and
 * waits until it says the routine is on. Returns the routine's row and the
 * chat it was set up in, where the owner goes on to manage it: the expert's
 * newest chat, which `/copilot?expertId=` opens, is the routine's own thread
 * once it has run.
 */
export async function setUpRoutine(
  page: Page,
  expert: Expert,
  { title, instructions }: { title: string; instructions: string },
) {
  const setup = scriptedRun("routine-setup");
  await page.goto(`/copilot?expertId=${expert.id}`);
  await sendAndWait(
    page,
    `Set up a routine called "${title}" that runs every minute with these ` +
      `instructions: <<<${instructions}>>> ${setup.marker}`,
    SETUP,
  );
  const chatID = await currentSessionID(page);
  expectEachTurnOnce(await readJournal(setup.nonce), SETUP);
  const routine = await findRoutine(expert.id, title);
  expect(routine.enabled, "the routine should be on").toBe(true);
  return { routine, chatID };
}

/** Sends a message in one of the expert's chats and waits for the script's
 * last words, the expert's answer. */
export async function askInChat(
  page: Page,
  chatID: string,
  message: string,
  script: ModelScript,
) {
  await page.goto(`/copilot?sessionId=${chatID}`);
  await sendAndWait(page, message, script);
}

async function sendAndWait(page: Page, message: string, script: ModelScript) {
  const input = page.getByRole("textbox", { name: "Chat message input" });
  await expect(input).toBeEditable();
  await input.fill(message);
  await awaitingAfter(
    page.waitForRequest(isChatStream("POST"), { timeout: REQUEST_TIMEOUT }),
    () => input.press("Enter"),
  );
  const answer = script.turns.at(-1)?.text ?? "";
  await expect(page.getByRole("log").getByText(answer)).toBeVisible({
    timeout: MODEL_TURN_TIMEOUT,
  });
}

interface HomeDashboard {
  recent_work?: {
    groups?: {
      actor: { kind: string; name: string };
      items?: { category: string; title: string }[];
    }[];
  } | null;
}

/** What Home's Recent work lists under the expert, as "category: title". */
export async function homeRecentWork(page: Page, expert: Expert) {
  const response = await page.request.get("/api/proxy/api/home");
  expect(response.ok(), `reading Home: ${response.status()}`).toBe(true);
  const home = (await response.json()) as HomeDashboard;
  return (home.recent_work?.groups ?? [])
    .filter(
      (group) =>
        group.actor.kind === "expert" && group.actor.name === expert.name,
    )
    .flatMap((group) => group.items ?? [])
    .map((item) => `${item.category}: ${item.title}`);
}

/** The scheduled chat jobs the Scheduled page lists. */
async function listFollowups(page: Page) {
  const response = await page.request.get("/api/proxy/api/schedules/followups");
  expect(response.ok(), `listing follow-ups: ${response.status()}`).toBe(true);
  return (await response.json()) as Followup[];
}

/** The routine's jobs, as the Scheduled page lists them. */
export async function routineJobs(page: Page, routineID: string) {
  return (await listFollowups(page)).filter(
    (job) => job.routine_id === routineID,
  );
}

async function findRoutine(expertID: string, title: string) {
  const rows = await routineRows(
    `WHERE "expertId" = $1 AND title = $2`,
    [expertID, title],
    "finding the routine",
  );
  expect(
    rows,
    `the expert should have one routine called ${title}`,
  ).toHaveLength(1);
  return rows[0];
}

export async function readRoutine(routineID: string) {
  const rows = await routineRows(
    `WHERE id = $1`,
    [routineID],
    "reading the routine",
  );
  expect(rows, `routine ${routineID} should exist`).toHaveLength(1);
  return rows[0];
}

async function routineRows(where: string, values: string[], purpose: string) {
  return withJourneyDatabase(purpose, async (client) => {
    const { rows } = await client.query(
      `SELECT id, title, "enabledAt" IS NOT NULL AND "firedAt" IS NULL AS enabled,
              "scheduleIds", "sessionId"
         FROM platform."ExpertRoutine" ${where}`,
      values,
    );
    return rows.map(
      (row): Routine => ({
        id: row.id,
        title: row.title,
        enabled: row.enabled,
        scheduleIDs: row.scheduleIds,
        sessionID: row.sessionId,
      }),
    );
  });
}

/** Waits for the routine's first run to make its thread, and returns it. */
export async function waitForThread(routineID: string) {
  const seen: { sessionID?: string | null } = {};
  await expect
    .poll(
      async () => (seen.sessionID = (await readRoutine(routineID)).sessionID),
      {
        message: "the routine's first run should make its thread",
        timeout: FIRE_TIMEOUT,
        intervals: [2_000],
      },
    )
    .toBeTruthy();
  expectPresent(seen.sessionID, "the routine's thread");
  return seen.sessionID;
}

/** How many runs the thread holds: the expert's messages saying `text`,
 * which each run ends with. */
export async function countRuns(page: Page, sessionID: string, text: string) {
  return (await savedMessages(page, sessionID)).filter(
    (message) =>
      message.role === "assistant" && (message.content ?? "").includes(text),
  ).length;
}

/** Waits until the thread holds at least `count` of the expert's `text`:
 * one a run. At least, as an every-minute routine may have run again by the
 * time it is read. */
export async function waitForRuns(
  page: Page,
  sessionID: string,
  text: string,
  count: number,
) {
  await expect
    .poll(() => countRuns(page, sessionID, text), {
      message: `the routine's thread should hold at least ${count} run(s) saying "${text}"`,
      timeout: FIRE_TIMEOUT,
      intervals: [2_000],
    })
    .toBeGreaterThanOrEqual(count);
}

/** The routine's failure streak, or null when it has none. */
export async function readStreak(routineID: string) {
  return withJourneyDatabase("reading the streak", async (client) => {
    const { rows } = await client.query(
      `SELECT "failureKey", "failureKind", provider, failures,
              "notifiedAt" IS NOT NULL AS told, "pausedAt" IS NOT NULL AS paused
         FROM platform."ScheduledChatStreak" WHERE "scheduleKey" = $1`,
      [routineID],
    );
    return (rows[0] as Streak | undefined) ?? null;
  });
}

/** The routine's paused alert, or null when it has none. */
export async function readAlert(routineID: string) {
  return withJourneyDatabase("reading the alert", async (client) => {
    const { rows } = await client.query(
      `SELECT status, "sentAt" IS NOT NULL AS sent
         FROM platform."AlertCondition" WHERE "causeKey" = $1`,
      [`scheduled_chat:${routineID}`],
    );
    return (rows[0] as Alert | undefined) ?? null;
  });
}

/** Waits for the third run in a row that failed the same way, which pauses
 * the routine, and returns its streak. */
export async function waitForPause(routineID: string) {
  const seen: { streak?: Streak | null } = {};
  await expect
    .poll(async () => (seen.streak = await readStreak(routineID))?.paused, {
      message: "three failed runs in a row should pause the routine",
      timeout: PAUSE_TIMEOUT,
      intervals: [2_000],
    })
    .toBe(true);
  expectPresent(seen.streak, "the paused routine's streak");
  return seen.streak;
}

/**
 * Moves the routine's pending alert back an hour, past the ten minutes the
 * alert engine waits before it emails (`ALERT_DEBOUNCE`), so its once-a-minute
 * pass decides it now.
 */
export async function maturePausedAlert(routineID: string) {
  const moved = await withJourneyDatabase("maturing the alert", (client) =>
    client.query(
      `UPDATE platform."AlertCondition"
          SET "createdAt" = "createdAt" - interval '1 hour'
        WHERE "causeKey" = $1 AND status = 'PENDING'`,
      [`scheduled_chat:${routineID}`],
    ),
  );
  expect(moved.rowCount, "the routine's pause should raise one alert").toBe(1);
}

/** Verifies the user's address the way they would, from the email it gets:
 * product email goes only to a verified address. */
export async function verifyAddress(page: Page, email: string) {
  const response = await page.request.post(
    "/api/auth/send-verification-email",
    { headers: authHeaders(), data: { email, callbackURL: "/home" } },
  );
  expect(
    response.ok(),
    `asking for a verification email: ${response.status()}`,
  ).toBe(true);
  const [message] = await waitForEmails(email, 1, {
    matching: (sent) => sent.subject === "Verify your AutoGPT Platform email",
  });
  await page.goto(emailLink(message, /\/api\/auth\/verify-email\?/));
  await expect(page).toHaveURL(/\/home$/);
}

/** The thread's turn, read from the stack's database: no route shows it. */
async function threadTurn(sessionID: string) {
  return withJourneyDatabase("reading the thread's turn", async (client) => {
    const { rows } = await client.query(
      `SELECT "chatStatus"::text AS status, metadata->>'_active_turn_id' AS turn
         FROM platform."ChatSession" WHERE id = $1`,
      [sessionID],
    );
    expect(rows, `chat ${sessionID} should exist`).toHaveLength(1);
    return {
      status: rows[0].status as string,
      turn: (rows[0].turn as string | null) ?? null,
    } satisfies ThreadTurn;
  });
}

/**
 * Checks no run starts in the paused routine's thread at the first minute
 * after the pause, when a run the pause failed to stop would start, and
 * returns the turn last run there once the thread is quiet. Called right
 * after the pause, it looks at the thread every second until `START_SLACK`
 * past that minute, and tells runs apart by when they were first seen. A run
 * fired at that minute can't be admitted before it, so:
 * - One first seen before that minute fired at the pause's minute or earlier:
 *   before the pause. It is let through however late it was admitted, short
 *   of almost a whole minute late, when the routine's cadence itself breaks
 *   down.
 * - One first seen at that minute or after fired after the pause, and fails
 *   this, the first such run included.
 */
export async function expectNoRunStarts(
  page: Page,
  sessionID: string,
  pausedAt: number,
) {
  const firstMinute = nextMinute(pausedAt);
  const seenBegun = await watchRunStarts(sessionID, firstMinute + START_SLACK);
  expect(
    seenBegun
      .filter((seen) => seen >= firstMinute)
      .map((seen) => new Date(seen).toISOString()),
    "no run should start while the routine is paused",
  ).toEqual([]);
  return waitForQuietThread(page, sessionID);
}

/** Checks no run has begun in the thread since `turn` was the last there:
 * none is in flight, and no turn has been stamped on it since. */
export async function expectNoRunSince(sessionID: string, turn: string) {
  expect(
    await threadTurn(sessionID),
    "no run should start while the routine is paused",
  ).toEqual({ status: "idle", turn });
}

/**
 * Looks at the thread every second until `until`, and returns when each run
 * that began meanwhile was first seen: when the look that saw it started, by
 * which it had been admitted. A run is in flight from its admission until its
 * slot is released, seconds at the least, so none comes and goes between
 * looks.
 */
async function watchRunStarts(sessionID: string, until: number) {
  const seenBegun: number[] = [];
  let before = await threadTurn(sessionID);
  for (let looking = Date.now(); looking < until; ) {
    await sleep(1_000);
    looking = Date.now();
    const now = await threadTurn(sessionID);
    if (runBegan(before, now)) seenBegun.push(looking);
    before = now;
  }
  return seenBegun;
}

/** Whether a run began between two looks at the thread: it went busy, or the
 * turn stamped on it changed, which a new admission clears. */
function runBegan(before: ThreadTurn, now: ThreadTurn) {
  const busy = (look: ThreadTurn) => look.status !== "idle";
  return (
    (busy(now) && !busy(before)) ||
    (before.turn !== null && now.turn !== before.turn)
  );
}

/** Waits for a run to start in the thread after `turn`: admitted, which
 * clears the turn the thread holds, or dispatched with a new one. */
export async function waitForRunStart(sessionID: string, turn: string) {
  await expect
    .poll(
      async () => {
        const now = await threadTurn(sessionID);
        return now.status !== "idle" || now.turn !== turn;
      },
      {
        message: "a run should start in the routine's thread",
        timeout: FIRE_TIMEOUT,
        intervals: [2_000],
      },
    )
    .toBe(true);
}

/**
 * Waits until no turn is in flight in the thread, and returns the turn last
 * run there. A turn counts from its admission until its slot is released,
 * after its reply is saved, so through the moments before it is stamped and
 * before it streams, when the chat has no active stream to show for it.
 */
export async function waitForQuietThread(page: Page, sessionID: string) {
  const seen: { turn?: string | null } = {};
  await expect
    .poll(
      async () => {
        const now = await threadTurn(sessionID);
        seen.turn = now.turn;
        return (
          now.status === "idle" &&
          now.turn !== null &&
          !(await hasActiveTurn(page, sessionID))
        );
      },
      {
        message: "the routine's thread should have no run in flight",
        timeout: FIRE_TIMEOUT,
        intervals: [2_000],
      },
    )
    .toBe(true);
  expectPresent(seen.turn, "the turn last run in the thread");
  return seen.turn;
}

/** The start of the minute after `ms`: when an every-minute routine next
 * fires. */
function nextMinute(ms: number) {
  return (Math.floor(ms / 60_000) + 1) * 60_000;
}

/** When the alert engine's next once-a-minute pass starts: the scheduler
 * keeps it on the pass's job, in the stack's database. */
export async function nextAlertPass() {
  return withJourneyDatabase(
    "reading the alert pass's next start",
    async (client) => {
      const { rows } = await client.query(
        `SELECT next_run_time
           FROM platform.apscheduler_jobs_batched_notifications
          WHERE id = 'flush_matured_alerts'`,
      );
      expect(rows, "the alert pass should be scheduled").toHaveLength(1);
      return Number(rows[0].next_run_time) * 1_000;
    },
  );
}

/** Waits until the alert pass due at `due` has run: until its job's next
 * start moves on, which it does as the pass starts, and then for as long as
 * an email that pass sent could wait in the queue. */
export async function waitForAlertPass(due: number) {
  const seen: { startedBy?: number } = {};
  await expect
    .poll(
      async () => {
        if (seen.startedBy === undefined && (await nextAlertPass()) > due) {
          seen.startedBy = Date.now();
        }
        return (
          seen.startedBy !== undefined &&
          Date.now() > seen.startedBy + QUEUED_EMAIL_TIMEOUT_MS
        );
      },
      {
        message: "the alert engine's next pass should run",
        // Its minute, one more should the scheduler be late, then the queue.
        timeout:
          Math.max(0, due - Date.now()) +
          60_000 +
          QUEUED_EMAIL_TIMEOUT_MS +
          15_000,
        intervals: [2_000],
      },
    )
    .toBe(true);
}

/** Fails unless `value` is set, and narrows it to its set type. */
function expectPresent<T>(
  value: T,
  description: string,
): asserts value is NonNullable<T> {
  expect(value ?? null, `${description} should be set`).not.toBeNull();
}

/**
 * Stops the routines a test made on the expert, whatever state the test left
 * them in: their jobs go, paused ones included, and their rows read as off,
 * so nothing fires into the tests after it. A fixture's teardown: it records
 * a failure of its own but never throws.
 */
export async function stopRoutines(page: Page, expertID: string) {
  try {
    const rows = await routineRows(
      `WHERE "expertId" = $1 AND source = 'OWNER'`,
      [expertID],
      "finding the routines to stop",
    );
    for (const row of rows) await stopRoutine(page, row);
  } catch (error) {
    expect
      .soft(error, `stopping expert ${expertID}'s routines`)
      .toBeUndefined();
  }
}

async function stopRoutine(
  page: Page,
  { id: routineID, scheduleIDs }: Routine,
) {
  try {
    // The jobs left are those whose delete never went through.
    const left = await deleteJobs(page, scheduleIDs);
    expect.soft(left, `deleting routine ${routineID}'s jobs`).toEqual([]);
    // Only what was deleted leaves the row. Switched off, a job that is left
    // removes itself when it next fires (the fire-time lookup
    // `disable_routine` relies on), so it can't run into the tests after.
    await withJourneyDatabase("switching the routine off", (client) =>
      client.query(
        `UPDATE platform."ExpertRoutine"
            SET "enabledAt" = NULL, "scheduleIds" = $2 WHERE id = $1`,
        [routineID, left],
      ),
    );
  } catch (error) {
    expect.soft(error, `stopping routine ${routineID}`).toBeUndefined();
  }
}

/**
 * Deletes each job, trying a failed one again while `DELETE_BUDGET` lasts,
 * and returns those whose delete it could not confirm. Every request is
 * awaited and capped by what is left of the budget, and none starts once it
 * is spent, so no delete goes out after teardown.
 */
async function deleteJobs(page: Page, ids: string[]) {
  const deadline = Date.now() + DELETE_BUDGET;
  let left = ids;
  let wait = 1_000;
  while (left.length > 0) {
    const failed: string[] = [];
    for (const id of left) {
      if (!(await deleteJob(page, id, deadline - Date.now()))) failed.push(id);
    }
    left = failed;
    const rest = deadline - Date.now();
    if (left.length === 0 || rest <= 0) break;
    await sleep(Math.min(wait, rest));
    wait = Math.min(wait * 2, 5_000);
  }
  return left;
}

/** Deletes one job within `budget`, and says whether it is gone: deleted, or
 * gone already (404). */
async function deleteJob(page: Page, id: string, budget: number) {
  if (budget <= 0) return false;
  const response = await page.request
    .delete(`/api/proxy/api/schedules/${id}`, { timeout: budget })
    .catch(() => null);
  return response !== null && (response.ok() || response.status() === 404);
}

/**
 * Does `act` while `waiting`, a waiter started before it, listens, and
 * returns what the waiter gets. The waiter is settled however `act` ends, so
 * it can't reject later with no one to hear it: if `act` throws, the waiter,
 * which is bounded, is waited out before the error goes on.
 */
export async function awaitingAfter<T>(
  waiting: Promise<T>,
  act: () => Promise<unknown>,
) {
  const outcome = waiting.then(
    (value) => ({ ok: true as const, value }),
    (error: unknown) => ({ ok: false as const, error }),
  );
  try {
    await act();
  } catch (error) {
    await outcome;
    throw error;
  }
  const settled = await outcome;
  if (!settled.ok) throw settled.error;
  return settled.value;
}
