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
    /** `saved` is what the server has: what was there before is no change, but
     *  it is one while something else is being saved. False if it is none. */
    keep: (text: ExpertSoulUpdate, saved: ExpertSoulUpdate) => {
      const { basedOn = [saved], isSaving = false } = read() ?? {};
      const isChange = isSaving || !isSameSoul(text, saved);
      if (key && isChange) keepSoul(key, { text, basedOn, isSaving });
      else if (key) dropSoul(key);
      return isChange;
    },
    drop: () => {
      if (key) dropSoul(key);
    },
    /** What is being saved is no change of somebody else's. */
    startSave: (sent: ExpertSoulUpdate) => {
      const now = read();
      if (!key || !now) return;
      keepSoul(key, {
        ...now,
        basedOn: [...now.basedOn, sent],
        isSaving: true,
      });
    },
    /** `saved` is what the server has by now: the text is dropped unless
     *  something else was typed since. */
    endSave: (saved: ExpertSoulUpdate) => {
      const now = read();
      if (!key || !now) return;
      if (isSameSoul(now.text, saved)) dropSoul(key);
      else keepSoul(key, { ...now, isSaving: false });
    },
  };
}
