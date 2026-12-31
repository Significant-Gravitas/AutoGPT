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

  return {
    kept,
    keep: (soul: ExpertSoulUpdate) => {
      if (key) keepSoul(key, soul);
    },
    drop: () => {
      if (key) dropSoul(key);
    },
    /** Drops it unless something else was typed since. */
    dropSaved: (saved: ExpertSoulUpdate) => {
      const current = key && useKeptSoulStore.getState().souls[key];
      if (current && isSameSoul(current, saved)) dropSoul(key);
    },
  };
}
