"use client";

import { useGetExpert } from "@/app/api/__generated__/endpoints/experts/experts";
import { useGetV1ListExecutionSchedulesForAUser } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { okData } from "@/app/api/helpers";
import { getExpertSchedules } from "../../../../../team/helpers";

/** Everything the profile shows about the chat's expert. With no expert the
 *  chat is Otto's and nothing is fetched. */
export function useProfileFace(expertId: string | null) {
  const expertQuery = useGetExpert(expertId ?? "", {
    query: { enabled: !!expertId, select: (res) => okData(res) ?? null },
  });
  const schedulesQuery = useGetV1ListExecutionSchedulesForAUser({
    query: { enabled: !!expertId, select: (res) => okData(res) ?? [] },
  });

  const expert = expertQuery.data ?? null;
  const schedules = expert
    ? getExpertSchedules(expert, schedulesQuery.data ?? [])
    : [];

  return {
    expert,
    schedules,
    isLoading: !!expertId && expertQuery.isLoading,
    isError: !!expertId && (expertQuery.isError || expertQuery.data === null),
  };
}
