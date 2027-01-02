export interface InvitedRole {
  is_admin: boolean | null;
  is_billing_manager: boolean | null;
}

/** What the invitation makes the person, with its article. */
export function invitedRole({ is_admin, is_billing_manager }: InvitedRole) {
  if (is_admin && is_billing_manager) return "an admin and billing manager";
  if (is_admin) return "an admin";
  if (is_billing_manager) return "a billing manager";
  return "a member";
}

/** The server's INVITATION_TTL_DAYS (orgs/invitation_routes.py). */
export const INVITATION_DAYS = 7;

export const INVITATIONS_STAY_OPEN = `Invitations stay open for ${INVITATION_DAYS} days.`;

/** How many an organization can send in an hour (orgs/invitation_limits.py). */
export const INVITATIONS_PER_HOUR = 60;

export function hourlyLimitReached(orgName: string) {
  return `${orgName} has sent ${INVITATIONS_PER_HOUR} invitations this hour. Try again later.`;
}

const DAY = { weekday: "short", month: "short", day: "numeric" } as const;

/** A day of the reader's: "Mon, Dec 28", which stays on one line. */
export function formatInvitationDay(day: Date | string) {
  return onOneLine(new Date(day).toLocaleDateString("en-US", DAY));
}

const HOUR_MS = 60 * 60 * 1000;

/**
 * How long an invitation stays open: "Mon, Dec 28". The day is the one its
 * email names (`_last_day` in org_invitation.py), the last that is open to its
 * end in every time zone. Once that day is over for the reader, it is the end
 * itself: "Tue, Dec 29, 11:00 AM".
 */
export function formatOpenUntil(expiresAt: Date | string, now = new Date()) {
  const { end, lastDay, isOver } = openUntil(expiresAt, now);
  return isOver
    ? end.toLocaleString("en-US", {
        ...DAY,
        hour: "numeric",
        minute: "2-digit",
      })
    : onOneLine(
        lastDay.toLocaleDateString("en-US", { ...DAY, timeZone: "UTC" }),
      );
}

/**
 * The days an invitation is still open, today counted: 1 on the day
 * `formatOpenUntil` names. Null once that day is over.
 */
export function openDaysLeft(expiresAt: Date | string, now = new Date()) {
  const { lastDay, isOver } = openUntil(expiresAt, now);
  if (isOver) return null;
  const last = Date.UTC(
    lastDay.getUTCFullYear(),
    lastDay.getUTCMonth(),
    lastDay.getUTCDate(),
  );
  const today = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate());
  return Math.round((last - today) / (24 * HOUR_MS)) + 1;
}

/** On the last day and the one before: "Ends today", "Ends tomorrow". Null on
 *  any other day. */
export function endsShortly(expiresAt: Date | string, now = new Date()) {
  const days = openDaysLeft(expiresAt, now);
  if (days === 1) return "Ends today";
  return days === 2 ? "Ends tomorrow" : null;
}

/** In a list: "7 days left", "Ends tomorrow", "Ends today". Once the last day is
 *  over, the end itself: "Ends Thu, 5:00 AM". */
export function openTimeLeft(expiresAt: Date | string, now = new Date()) {
  const days = openDaysLeft(expiresAt, now);
  if (days === null) return `Ends ${formatOpenEnd(expiresAt)}`;
  return endsShortly(expiresAt, now) ?? `${days} days left`;
}

/** The end of an invitation whose last day is over: "Thu, 5:00 AM". */
export function formatOpenEnd(expiresAt: Date | string) {
  const end = new Date(expiresAt);
  const day = end.toLocaleDateString("en-US", { weekday: "short" });
  const time = end.toLocaleTimeString("en-US", {
    hour: "numeric",
    minute: "2-digit",
  });
  return onOneLine(`${day}, ${time}`);
}

function openUntil(expiresAt: Date | string, now: Date) {
  const end = new Date(expiresAt);
  // A day ends last in UTC-12, so there the day before is over.
  const lastDay = new Date(end.getTime() - 36 * HOUR_MS);
  const isOver =
    now >=
    new Date(
      lastDay.getUTCFullYear(),
      lastDay.getUTCMonth(),
      lastDay.getUTCDate() + 1,
    );
  return { end, lastDay, isOver };
}

function onOneLine(text: string) {
  return text.replaceAll(" ", "\u00a0");
}

/** The second line of an invitation's row: "As a member · until Mon, Dec 28". */
export function invitationRowDetail(
  invitation: InvitedRole & { expires_at: Date | string },
) {
  return `As ${invitedRole(invitation)} · until\u00a0${formatOpenUntil(invitation.expires_at)}`;
}

/** What joining means for the person, by the role they are invited to. */
export function joiningMeans(orgName: string, role: InvitedRole) {
  return `You'll work there with ${workThere(orgName, role)}. ${orgName} pays for the work you do.`;
}

function workThere(
  orgName: string,
  { is_admin, is_billing_manager }: InvitedRole,
) {
  if (is_admin && is_billing_manager) {
    return `Otto, and manage ${orgName}'s people, teams, plan and spend`;
  }
  if (is_admin) return `Otto, and manage ${orgName}'s people and teams`;
  if (is_billing_manager) return `Otto, and see ${orgName}'s plan and spend`;
  return `Otto and the workflows ${orgName} has built`;
}

const LONGEST_NAME_ON_A_BUTTON = 24;

/** "Join Acme", or "Join" when the name is too long for a button. */
export function buttonWithName(verb: string, name: string, short = verb) {
  return [...name].length > LONGEST_NAME_ON_A_BUTTON
    ? short
    : `${verb} ${name}`;
}
