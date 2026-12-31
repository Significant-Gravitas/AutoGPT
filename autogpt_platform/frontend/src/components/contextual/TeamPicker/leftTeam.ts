import { Key, storage } from "@/services/storage/local-storage";

// The remembered team's name, kept beside its id: once the person has left the
// team, the server no longer names it, and the next form has to say so.
interface NotedTeam {
  id: string;
  name: string;
  hasLeft?: boolean;
}

/** Whose note it is: one person's, in one organization, so that nobody else on
 *  the same computer reads it. Null while either isn't known. */
export function getTeamNoteKey(
  userId: string | undefined,
  orgId: string | null,
) {
  return userId && orgId ? `${userId}:${orgId}` : null;
}

function readAll(): Record<string, NotedTeam> {
  try {
    const parsed: unknown = JSON.parse(
      storage.get(Key.NEW_WORK_TEAM_NAMES) ?? "{}",
    );
    return parsed && typeof parsed === "object"
      ? (parsed as Record<string, NotedTeam>)
      : {};
  } catch {
    return {};
  }
}

function write(key: string, noted: NotedTeam | null) {
  const { [key]: _, ...others } = readAll();
  storage.set(
    Key.NEW_WORK_TEAM_NAMES,
    JSON.stringify(noted ? { ...others, [key]: noted } : others),
  );
}

export function noteTeamName(key: string, id: string, name: string) {
  const noted = readAll()[key];
  if (noted?.id === id && noted.name === name && !noted.hasLeft) return;
  write(key, { id, name });
}

export function noteTeamLeft(key: string, id: string) {
  const noted = readAll()[key];
  if (noted?.id === id) write(key, { ...noted, hasLeft: true });
}

/** The team new work went to until the person left it, until a form has said
 *  so. */
export function getLeftTeam(key: string) {
  const noted = readAll()[key];
  return noted?.hasLeft ? noted : null;
}

export function forgetLeftTeam(key: string) {
  if (getLeftTeam(key)) write(key, null);
}
