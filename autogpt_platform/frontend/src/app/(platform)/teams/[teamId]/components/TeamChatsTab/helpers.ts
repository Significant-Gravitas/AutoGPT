import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";

import { firstName } from "../../../people";

/** The most chats, and the most files, one request here returns. */
export const TEAM_CHAT_LIMIT = 100;
export const TEAM_FILE_LIMIT = 100;

/** The chats the box shows before "All {n} of your chats here". */
export const CHATS_SHOWN = 4;
export const WORKFLOWS_SHOWN = 3;
/** Initials shown before "+{n}". */
export const FACES_SHOWN = 5;

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

/** A person's own chats in a team. The ones they share with others have no
 *  place on this page yet. */
export function ownChats(sessions: SessionSummaryResponse[]) {
  return sessions.filter((session) => !session.is_multiplayer);
}

export function chatTitle(session: SessionSummaryResponse) {
  return session.title?.trim() || "Untitled chat";
}

/** "Mar 3", with the year when it is not this year. */
export function formatDay(value: Date | string, now: number) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  const sameYear = date.getFullYear() === new Date(now).getFullYear();
  return date.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    ...(sameYear ? {} : { year: "numeric" }),
  });
}

/** When a chat last moved: "5m", "2h", "3d", then the day. */
export function formatChatTime(value: Date | string, now: number) {
  const age = now - new Date(value).getTime();
  if (Number.isNaN(age)) return "";
  if (age < MINUTE) return "now";
  if (age < HOUR) return `${Math.floor(age / MINUTE)}m`;
  if (age < DAY) return `${Math.floor(age / HOUR)}h`;
  if (age < 7 * DAY) return `${Math.floor(age / DAY)}d`;
  return formatDay(value, now);
}

/** When a workflow last ran, as the end of "ran …". */
export function formatRunTime(value: Date | string, now: number) {
  const date = new Date(value);
  const age = now - date.getTime();
  if (Number.isNaN(age)) return "";
  if (age < MINUTE) return "just now";
  if (age < HOUR) return `${Math.floor(age / MINUTE)} min ago`;
  const days = calendarDaysBetween(date, new Date(now));
  if (days === 0) return `${Math.floor(age / HOUR)}h ago`;
  if (days === 1) return "yesterday";
  if (days < 7) return date.toLocaleDateString("en-US", { weekday: "short" });
  return formatDay(date, now);
}

function calendarDaysBetween(from: Date, to: Date) {
  const midnight = (date: Date) =>
    Date.UTC(date.getFullYear(), date.getMonth(), date.getDate());
  return Math.round((midnight(to) - midnight(from)) / DAY);
}

/** The team's admins first, then whoever has been in it longest. */
export function sortForFaces(members: TeamMemberResponse[]) {
  return [...members].sort(
    (a, b) =>
      Number(b.is_admin) - Number(a.is_admin) ||
      new Date(a.joined_at).getTime() - new Date(b.joined_at).getTime(),
  );
}

/** "Team admin: Nadia", "Team admins: you and Priya", "Team admins: Nadia and
 *  2 others". */
export function describeTeamAdmins(
  members: TeamMemberResponse[],
  userID: string | null,
) {
  const admins = sortForFaces(members)
    .filter((member) => member.is_admin)
    .sort((a, b) => Number(b.user_id === userID) - Number(a.user_id === userID))
    .map((admin) => (admin.user_id === userID ? "you" : firstName(admin)));
  if (!admins.length) return null;
  if (admins.length === 1) return `Team admin: ${admins[0]}`;
  if (admins.length === 2) return `Team admins: ${admins[0]} and ${admins[1]}`;
  return `Team admins: ${admins[0]} and ${admins.length - 1} others`;
}

/** How many of a row's pills fit beside the button for the rest, which is
 *  only there when they don't all fit. */
export function countFittingPills(
  widths: number[],
  available: number,
  gap: number,
  moreWidth: number,
) {
  const total = widths.reduce((sum, width) => sum + width + gap, -gap);
  if (total <= available) return widths.length;
  let used = moreWidth;
  let count = 0;
  for (const width of widths) {
    used += width + gap;
    if (used > available) break;
    count += 1;
  }
  return count;
}
