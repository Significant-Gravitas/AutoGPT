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

/** How many days off the day `formatOpenUntil` names is: 0 is today. */
export function daysStillOpen(expiresAt: Date | string, now = new Date()) {
  const { end, lastDay, isOver } = openUntil(expiresAt, now);
  const day = isOver
    ? Date.UTC(end.getFullYear(), end.getMonth(), end.getDate())
    : Date.UTC(
        lastDay.getUTCFullYear(),
        lastDay.getUTCMonth(),
        lastDay.getUTCDate(),
      );
  const today = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate());
  return Math.round((day - today) / (24 * HOUR_MS));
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
