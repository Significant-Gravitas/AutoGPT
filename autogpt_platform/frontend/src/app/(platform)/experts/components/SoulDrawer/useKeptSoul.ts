import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import {
  isSoulWaiting,
  soulKey,
  tellSoul,
  UNKNOWN_SOUL,
  useKeptSoulStore,
} from "@/services/experts/kept-souls";
import { useOrgTeamStore } from "@/services/org-team/store";
import { useEffect } from "react";

type Expert = ExpertSoulUpdate & { id: string };

/** What was typed into an expert's Soul and isn't saved: the same wherever in
 *  the app the expert is opened, and another one's in each organization. */
export function useKeptSoul(expertID: string) {
  const key = useSoulKey()(expertID);
  const state = useKeptSoulStore(({ souls }) => souls[key] ?? UNKNOWN_SOUL);
  return { key, state };
}

/** Whether an expert has text in the Soul that isn't saved. It changes with the
 *  first letter and the last, not with each. */
export function useIsSoulWaiting(expertID: string | null) {
  const keyOf = useSoulKey();
  return useKeptSoulStore(
    ({ souls }) =>
      expertID !== null &&
      isSoulWaiting(souls[keyOf(expertID)] ?? UNKNOWN_SOUL),
  );
}

/** Experts as the server had them `at` that time. Whatever reads some says so,
 *  and the newest counts. */
export function useReadSouls(experts: Expert[], at: number) {
  const keyOf = useSoulKey();
  useEffect(() => {
    for (const expert of experts) {
      tellSoul(keyOf(expert.id), { type: "read", soul: expert, at });
    }
  });
}

function useSoulKey() {
  const userID = useAuthStore((state) => state.user?.id ?? null);
  const orgID = useOrgTeamStore((state) => state.activeOrgID);
  return (expertID: string) => soulKey(userID, orgID, expertID);
}
