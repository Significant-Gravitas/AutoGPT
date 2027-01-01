import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import {
  dropSoul,
  keepSoul,
  type SoulField,
  soulKey,
  useKeptSoulStore,
} from "@/services/experts/kept-souls";
import { useOrgTeamStore } from "@/services/org-team/store";
import { isSavedAs, isWaiting, soulOf, typedFields } from "./helpers";

type Expert = ExpertSoulUpdate & { id: string };

/** Whether an expert has text in the Soul that isn't saved. It changes with the
 *  first letter and the last, not with each. */
export function useIsSoulWaiting(expert: Expert | null) {
  const key = useSoulKey(expert?.id ?? "");
  return useKeptSoulStore(
    ({ souls }) => expert !== null && isWaiting(souls[key] ?? null, expert),
  );
}

/** What was typed into an expert's Soul and isn't saved: the same wherever in
 *  the app the expert is opened, and another one's in each organization. */
export function useKeptSoul(expert: Expert) {
  const key = useSoulKey(expert.id);
  const kept = useKeptSoulStore(({ souls }) => souls[key] ?? null);

  // As it is by now, also for a save whose panel has gone.
  function read() {
    return useKeptSoulStore.getState().souls[key] ?? null;
  }

  /** Drops the fields that read as the server has them. */
  function settle(server: ExpertSoulUpdate) {
    const typed = typedFields(read()).filter(
      ([field, { text }]) => !isSavedAs(text, server[field]),
    );
    keepSoul(key, { typed: Object.fromEntries(typed), isSaving: false });
  }

  return {
    kept,
    read,
    type: (field: SoulField, text: string) => {
      const { typed = {}, isSaving = false } = read() ?? {};
      const { [field]: before, ...others } = typed;
      // What was there before is no change, except while something else is
      // being saved.
      const isChange = isSaving || text !== expert[field];
      const basedOn = before?.basedOn ?? [expert[field]];
      keepSoul(key, {
        typed: isChange ? { ...others, [field]: { text, basedOn } } : others,
        isSaving,
      });
    },
    drop: () => dropSoul(key),
    /** What is being saved is no change of somebody else's. */
    startSave: (sent: ExpertSoulUpdate) => {
      const typed = typedFields(read()).map(([field, { text, basedOn }]) => [
        field,
        { text, basedOn: [...basedOn, sent[field]] },
      ]);
      keepSoul(key, { typed: Object.fromEntries(typed), isSaving: true });
    },
    /** What was typed since goes on waiting. */
    endSave: (sent: ExpertSoulUpdate) => settle(sent),
    failSave: () => settle(soulOf(expert)),
  };
}

function useSoulKey(expertID: string) {
  const userID = useAuthStore((state) => state.user?.id ?? null);
  const orgID = useOrgTeamStore((state) => state.activeOrgID);
  return soulKey(userID, orgID, expertID);
}
