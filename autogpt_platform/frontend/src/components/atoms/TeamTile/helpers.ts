// Category hues, never statuses: a team's tint only tells teams apart.
const TILE_TONES = [
  "bg-sky/10 text-sky-foreground",
  "bg-pink/10 text-pink-foreground",
  "bg-orange/10 text-orange-foreground",
  "bg-yellow/10 text-yellow-foreground",
  "bg-indigo/10 text-indigo",
] as const;

const DEFAULT_TEAM_TONE = "bg-fill-soft text-foreground-strong";

/** The same tint for a team on every screen, picked from its id. */
export function getTeamTileTone(teamId: string, isDefault: boolean) {
  if (isDefault) return DEFAULT_TEAM_TONE;
  const sum = [...teamId].reduce((total, ch) => total + ch.charCodeAt(0), 0);
  return TILE_TONES[sum % TILE_TONES.length];
}

export function getTeamInitial(name: string) {
  // By code point: half an emoji renders as a broken character.
  const [initial] = name.trim();
  return initial?.toUpperCase() ?? "?";
}
