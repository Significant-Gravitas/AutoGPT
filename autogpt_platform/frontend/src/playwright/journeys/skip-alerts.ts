import { expect } from "@playwright/test";
import type { CapturedEmail } from "./fake-postmark";
import { withJourneyDatabase } from "./journey-database";

// The owner's alert about a schedule whose runs are skipped (#17489), as the
// alert engine keeps it. Nothing in the app lists alerts, so they are read
// from, and their debounce ended in, the stack's database.

/**
 * The alert engine looks for matured alerts once a minute, and the email it
 * builds then waits in RabbitMQ for the notification service.
 */
export const ALERT_EMAIL_TIMEOUT_MS = 150_000;
/**
 * One more of the alert engine's once-a-minute passes, with room to spare:
 * the pass that sends an email has already decided the rest of that owner's
 * matured alerts, so this only covers a decision a later pass has to redo.
 */
export const ONE_MORE_ALERT_PASS_MS = 75_000;
// How far back an alert is moved: a day, far past the alert engine's
// ten-minute debounce (ALERT_DEBOUNCE in backend/notifications/alerts.py), so
// that the next pass decides about it. It must stay longer than that
// debounce, or the email waits time out.
const MOVED_BACK = "1 day";

/** Whether the email is a skipped-runs alert, by its subject
 * (ScheduleSkippedCause in backend/notifications/alert_causes.py). */
export function isSkipAlert(email: CapturedEmail) {
  return email.subject.includes(" is skipping its scheduled runs: ");
}

/**
 * The statuses of the skipped-runs alerts raised for the schedule, oldest
 * first: PENDING until the alert engine sends it (SENT) or finds it out of
 * date (RESOLVED). The engine keeps one per notice
 * (`schedule_skipped:<schedule id>:<generation>`).
 */
export async function skipAlertStatuses(ownerID: string, scheduleID: string) {
  return withJourneyDatabase(
    "reading the schedule's alerts",
    async (client) => {
      const result = await client.query<{ status: string }>(
        `SELECT status FROM platform."AlertCondition"
        WHERE "userId" = $1 AND cause = 'SCHEDULE_SKIPPED'
          AND "causeKey" LIKE $2
        ORDER BY "createdAt"`,
        [ownerID, `schedule_skipped:${scheduleID}:%`],
      );
      return result.rows.map((row) => row.status);
    },
  );
}

/** Waits for the skipped fire's alert to be raised. */
export async function waitForASkipAlert(ownerID: string, scheduleID: string) {
  await expect
    .poll(() => skipAlertStatuses(ownerID, scheduleID), {
      message: "the skipped fire should raise an alert for its owner",
      timeout: 30_000,
      intervals: [1_000],
    })
    .toEqual(["PENDING"]);
}

/**
 * Moves the schedules' pending alerts back past the alert engine's
 * ten-minute debounce, as if that time had passed, so its next pass, within
 * a minute, decides about them. The debounce is a fixed product timer, far
 * longer than a journey can wait. Moving an alert back also moves when it
 * counts as raised, which the engine compares with the schedule's runs, so do
 * it only for a schedule that has never run.
 */
export async function endTheAlertDebounce(
  ownerID: string,
  scheduleIDs: string[],
) {
  const moved = await withJourneyDatabase(
    "ending the alerts' debounce",
    async (client) => {
      const result = await client.query(
        `UPDATE platform."AlertCondition"
            SET "createdAt" = "createdAt" - $3::interval
          WHERE "userId" = $1 AND cause = 'SCHEDULE_SKIPPED'
            AND status = 'PENDING' AND "causeKey" LIKE ANY ($2::text[])`,
        [
          ownerID,
          scheduleIDs.map((id) => `schedule_skipped:${id}:%`),
          MOVED_BACK,
        ],
      );
      return result.rowCount;
    },
  );
  if (moved !== scheduleIDs.length) {
    const found = Object.fromEntries(
      await Promise.all(
        scheduleIDs.map(async (id) => [
          id,
          await skipAlertStatuses(ownerID, id),
        ]),
      ),
    );
    expect(
      moved,
      `each schedule should have one pending alert to move; their alerts are ${JSON.stringify(found)}`,
    ).toBe(scheduleIDs.length);
  }
}

/**
 * Waits for the alert engine to decide about the schedule's alert, once its
 * debounce is over, and returns the statuses it left. The decision and the
 * email are one pass: an alert found out of date is resolved, and that pass
 * sends nothing for it.
 */
export async function waitForTheAlertEngine(
  ownerID: string,
  scheduleID: string,
  timeout = ALERT_EMAIL_TIMEOUT_MS,
) {
  let statuses: string[] = [];
  await expect
    .poll(
      async () => {
        statuses = await skipAlertStatuses(ownerID, scheduleID);
        return statuses.includes("PENDING") ? "pending" : "decided";
      },
      {
        message: "the alert engine should decide about the schedule's alert",
        timeout,
        intervals: [2_000],
      },
    )
    .toBe("decided");
  return statuses;
}

/** The causes of every alert raised for the owner, oldest first. */
export async function alertCauses(ownerID: string) {
  return withJourneyDatabase("reading the owner's alerts", async (client) => {
    const result = await client.query<{ cause: string }>(
      `SELECT cause FROM platform."AlertCondition"
        WHERE "userId" = $1 ORDER BY "createdAt"`,
      [ownerID],
    );
    return result.rows.map((row) => row.cause);
  });
}
