// Category hues, never statuses: a team's tint only tells teams apart.
const TILE_TONES = [
  "bg-sky/10 text-sky-foreground",
  "bg-pink/10 text-pink-foreground",
  "bg-orange/10 text-orange-foreground",
  "bg-yellow/10 text-yellow-foreground",
  "bg-indigo/10 text-indigo",
] as const;

const DEFAULT_TEAM_TONE = "bg-fill-soft text-foreground-strong";

// A box in the team's colour, in the tones' order.
const BOX_TONES = [
  "border-sky/20 bg-sky/5",
  "border-pink/20 bg-pink/5",
  "border-orange/20 bg-orange/5",
  "border-yellow/20 bg-yellow/5",
  "border-indigo/20 bg-indigo/5",
] as const;

const DEFAULT_BOX_TONE = "border-separator bg-surface-hover";

/** The same tint for a team on every screen, picked from its id. */
export function getTeamTileTone(teamId: string, isDefault: boolean) {
  return isDefault ? DEFAULT_TEAM_TONE : TILE_TONES[getToneIndex(teamId)];
}

/** The border and fill of a box that holds what a team shares. */
export function getTeamBoxTone(teamId: string, isDefault: boolean) {
  return isDefault ? DEFAULT_BOX_TONE : BOX_TONES[getToneIndex(teamId)];
}

function getToneIndex(teamId: string) {
  const sum = [...teamId].reduce((total, ch) => total + ch.charCodeAt(0), 0);
  return sum % TILE_TONES.length;
}

export function getTeamInitial(name: string) {
  // By code point: half an emoji renders as a broken character.
  const [initial] = name.trim();
  return initial?.toUpperCase() ?? "?";
}
