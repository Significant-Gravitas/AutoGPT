import { Key, storage } from "@/services/storage/local-storage";

// The remembered team's name, kept beside its id: once the person has left the
// team, the server no longer names it, and the next form has to say so.
interface NotedTeam {
  id: string;
  name: string;
  hasLeft?: boolean;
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

function write(orgId: string, noted: NotedTeam | null) {
  const { [orgId]: _, ...others } = readAll();
  storage.set(
    Key.NEW_WORK_TEAM_NAMES,
    JSON.stringify(noted ? { ...others, [orgId]: noted } : others),
  );
}

export function noteTeamName(orgId: string, id: string, name: string) {
  const noted = readAll()[orgId];
  if (noted?.id === id && noted.name === name && !noted.hasLeft) return;
  write(orgId, { id, name });
}

export function noteTeamLeft(orgId: string, id: string) {
  const noted = readAll()[orgId];
  if (noted?.id === id) write(orgId, { ...noted, hasLeft: true });
}

/** The team new work went to until the person left it, until a form has said
 *  so. */
export function getLeftTeam(orgId: string) {
  const noted = readAll()[orgId];
  return noted?.hasLeft ? noted : null;
}

export function forgetLeftTeam(orgId: string) {
  if (getLeftTeam(orgId)) write(orgId, null);
}
