// A message to finish on Home, handed over by a share the share sheet
// couldn't send. One at a time, matched to the Home request that carries it,
// so reading it again on a later render gives the same draft.
export interface HomeDraft {
  text: string;
  /** Files already uploaded to the workspace. */
  files: { id: string; name: string; isImage: boolean }[];
}

let latest: { at: string; draft: HomeDraft } | null = null;

export function setHomeDraft(at: string, draft: HomeDraft) {
  latest = { at, draft };
}

export function homeDraftFor(at: string | undefined) {
  return at !== undefined && latest?.at === at ? latest.draft : null;
}

/** Called once the draft is sent, so Home opening again doesn't bring it back. */
export function clearHomeDraft(at?: string) {
  if (at === undefined || latest?.at === at) latest = null;
}
