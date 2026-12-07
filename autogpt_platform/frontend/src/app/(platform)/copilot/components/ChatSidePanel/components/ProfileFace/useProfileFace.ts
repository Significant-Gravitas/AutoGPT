"use client";

import {
  useGetExpert,
  useListExpertRuns,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { useGetV1ListExecutionSchedulesForAUser } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { useListCopilotSkills } from "@/app/api/__generated__/endpoints/skills/skills";
import { okData } from "@/app/api/helpers";
import { getExpertSchedules } from "../../../../../team/helpers";
import type { ProfileListErrors } from "./helpers";

/** Everything the profile shows about the chat's expert. With no expert the
 *  chat is Otto's and nothing is fetched. */
export function useProfileFace(expertId: string | null) {
  const enabled = !!expertId;
  const expertQuery = useGetExpert(expertId ?? "", {
    query: { enabled, select: (res) => okData(res) ?? null },
  });
  const schedulesQuery = useGetV1ListExecutionSchedulesForAUser({
    query: { enabled, select: (res) => okData(res) ?? [] },
  });
  const runsQuery = useListExpertRuns(expertId ?? "", {
    query: { enabled, select: (res) => okData(res) ?? [] },
  });
  // The expert's own copies first, then the library's, for a line about
  // each skill; a name neither knows is listed on its own.
  const ownSkillsQuery = useListCopilotSkills(
    { expert_id: expertId },
    { query: { enabled, select: (res) => okData(res) ?? [] } },
  );
  const librarySkillsQuery = useListCopilotSkills(undefined, {
    query: { enabled, select: (res) => okData(res) ?? [] },
  });

  const expert = expertQuery.data ?? null;
  const schedules = expert
    ? getExpertSchedules(expert, schedulesQuery.data ?? [])
    : [];
  const known = [
    ...(ownSkillsQuery.data ?? []),
    ...(librarySkillsQuery.data ?? []),
  ];
  const skills = (expert?.skills ?? []).map((name) => ({
    name,
    description: known.find(
      (skill) => skill.name.toLowerCase() === name.toLowerCase(),
    )?.description,
  }));

  const listErrors: ProfileListErrors = {
    schedules: schedulesQuery.isError ? schedulesQuery.refetch : undefined,
    runs: runsQuery.isError ? runsQuery.refetch : undefined,
  };

  return {
    expert,
    schedules,
    skills,
    runs: runsQuery.data ?? [],
    listErrors,
    isLoading: enabled && expertQuery.isLoading,
    isError: enabled && (expertQuery.isError || expertQuery.data === null),
  };
}
