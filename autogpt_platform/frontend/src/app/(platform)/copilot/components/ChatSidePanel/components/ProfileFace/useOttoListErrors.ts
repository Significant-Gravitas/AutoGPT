"use client";

import { useListExperts } from "@/app/api/__generated__/endpoints/experts/experts";
import { useGetV2ListLibraryAgentsInfinite } from "@/app/api/__generated__/endpoints/library/library";
import { useGetV1ListExecutionSchedulesForAUser } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { useListCopilotSkills } from "@/app/api/__generated__/endpoints/skills/skills";
import { getPaginationNextPageNumber } from "@/app/api/helpers";
import type { ProfileListErrors } from "./helpers";

/** Which of Otto's lists failed to load. They are the same reads as his page
 *  (`useAutopilotPage`, which reports only one error for all of them), so
 *  these share its cache and fetch nothing more. Each list is split from
 *  the hired experts', so it fails when the experts do too. */
export function useOttoListErrors(): ProfileListErrors {
  const experts = useListExperts();
  const schedules = useGetV1ListExecutionSchedulesForAUser();
  const library = useGetV2ListLibraryAgentsInfinite(
    { page: 1, page_size: 100, is_hidden: false },
    { query: { getNextPageParam: getPaginationNextPageNumber } },
  );
  const skills = useListCopilotSkills();

  function retryWith(
    ...queries: { isError: boolean; refetch: () => unknown }[]
  ) {
    const failed = queries.filter((query) => query.isError);
    if (failed.length === 0) return undefined;
    return () => Promise.all(failed.map((query) => query.refetch()));
  }

  return {
    schedules: retryWith(experts, schedules),
    workflows: retryWith(experts, library),
    skills: retryWith(experts, skills),
  };
}
