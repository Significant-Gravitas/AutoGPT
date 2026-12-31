import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import {
  dropSoul,
  keepSoul,
  soulKey,
  useKeptSoulStore,
} from "@/services/experts/kept-souls";
import { useOrgTeamStore } from "@/services/org-team/store";
import { isSameSoul } from "./helpers";

/** What was typed into an expert's Soul and isn't saved: the same wherever in
 *  the app the expert is opened, and another one's in each organization. */
export function useKeptSoul(expertID: string | null) {
  const userID = useAuthStore((state) => state.user?.id ?? null);
  const orgID = useOrgTeamStore((state) => state.activeOrgID);
  const key = expertID && soulKey(userID, orgID, expertID);
  const kept = useKeptSoulStore((state) =>
    key ? (state.souls[key] ?? null) : null,
  );

  // As it is by now, also for a save whose panel has gone.
  function read() {
    return key ? useKeptSoulStore.getState().souls[key] : undefined;
  }

  return {
    kept,
    /** `saved` is what the server had when the first letter was typed. */
    keep: (text: ExpertSoulUpdate, saved: ExpertSoulUpdate) => {
      if (key) keepSoul(key, { text, basedOn: read()?.basedOn ?? [saved] });
    },
    drop: () => {
      if (key) dropSoul(key);
    },
    /** What is being saved is no change of somebody else's. */
    startSave: (sent: ExpertSoulUpdate) => {
      const now = read();
      if (key && now)
        keepSoul(key, { ...now, basedOn: [...now.basedOn, sent] });
    },
    /** Drops it unless something else was typed since. */
    endSave: (sent: ExpertSoulUpdate) => {
      const now = read();
      if (key && now && isSameSoul(now.text, sent)) dropSoul(key);
    },
  };
}
