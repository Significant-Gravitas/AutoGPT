import { getGetHomeDashboardQueryOptions } from "@/app/api/__generated__/endpoints/home/home";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import { okData } from "@/app/api/helpers";
import type { QueryClient } from "@tanstack/react-query";

/** What Home says a team's expert needs from whoever manages it. */
export function findNeeds(attention: HomeAttentionItem[], expertID: string) {
  return attention.filter((item) => item.team_expert?.expert_id === expertID);
}

export function isPause({ team_expert }: HomeAttentionItem) {
  return team_expert?.action === "resume";
}

interface Pause {
  /** Its weekly budget did it, so nobody has to be asked. */
  isByBudget: boolean;
  whoPausedIt: string | null;
}

/** Who paused it. The expert doesn't say, only Home's list does, which is read
 *  anew. Where that fails a person may have done it. */
export async function readPause(
  queryClient: QueryClient,
  expertID: string,
): Promise<Pause> {
  try {
    const home = okData(
      await queryClient.fetchQuery({
        ...getGetHomeDashboardQueryOptions(),
        staleTime: 0,
      }),
    );
    const pause = findNeeds(home?.attention ?? [], expertID).find(isPause);
    if (!pause) return { isByBudget: false, whoPausedIt: null };
    return pause.team_expert?.paused_by_a_person
      ? { isByBudget: false, whoPausedIt: pause.description }
      : { isByBudget: true, whoPausedIt: null };
  } catch {
    return { isByBudget: false, whoPausedIt: null };
  }
}
