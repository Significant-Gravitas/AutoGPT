import { withJourneyDatabase } from "./journey-database";

/**
 * Proves a journey user's email address, which a real user does by opening the
 * link we mail them. A trial, the onboarding credit that gives a fresh user a
 * balance, and a refund all require a proven address, and a journey cannot
 * read the mail.
 *
 * Needs the stack's database (see withJourneyDatabase), so it is skipped on a
 * preview, where PLAYWRIGHT_JOURNEY_EMAIL's account has proven its own.
 */
export async function proveJourneyEmail(userID: string) {
  if (
    !process.env.PLAYWRIGHT_JOURNEY_DATABASE_URL &&
    !process.env.DATABASE_URL
  ) {
    return;
  }
  await withJourneyDatabase(
    "proving a journey user's email",
    async (client) => {
      const result = await client.query(
        `UPDATE platform."UserAuthIdentity" SET "emailVerified" = true WHERE id = $1`,
        [userID],
      );
      if (result.rowCount !== 1) {
        throw new Error(`no auth identity ${userID} to prove the email of`);
      }
    },
  );
}
