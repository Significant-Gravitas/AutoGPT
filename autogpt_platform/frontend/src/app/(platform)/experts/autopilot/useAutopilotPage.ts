import { useListExperts } from "@/services/experts/scoped-queries";
import { useGetV2ListLibraryAgentsInfinite } from "@/app/api/__generated__/endpoints/library/library";
import { useGetV1ListExecutionSchedulesForAUser } from "@/app/api/__generated__/endpoints/schedules/schedules";
import { useListCopilotSkills } from "@/services/skills/scoped-queries";
import { Expert } from "@/app/api/__generated__/models/expert";
import {
  getPaginationNextPageNumber,
  okData,
  unpaginate,
} from "@/app/api/helpers";
import { useEffect } from "react";
import {
  getAutopilotSkills,
  getAutopilotWorkflows,
  getHiredExperts,
  getTeamSchedules,
} from "../helpers";

export function useAutopilotPage() {
  const expertsQuery = useListExperts({
    query: { select: (res) => (okData(res) ?? []) as Expert[] },
  });
  const schedulesQuery = useGetV1ListExecutionSchedulesForAUser({
    query: { select: (res) => okData(res) ?? [] },
  });
  const libraryQuery = useGetV2ListLibraryAgentsInfinite(
    { page: 1, page_size: 100, is_hidden: false },
    { query: { getNextPageParam: getPaginationNextPageNumber } },
  );
  const skillsQuery = useListCopilotSkills(undefined, {
    query: { select: (res) => okData(res) ?? [] },
  });

  // Otto owns every library workflow no expert has claimed, so the
  // whole library has to be in hand before the split is derived.
  const { hasNextPage, isFetchingNextPage, fetchNextPage } = libraryQuery;
  useEffect(() => {
    if (hasNextPage && !isFetchingNextPage) void fetchNextPage();
  }, [hasNextPage, isFetchingNextPage, fetchNextPage]);

  const experts = getHiredExperts(expertsQuery.data ?? []);
  const allSchedules = schedulesQuery.data ?? [];
  const schedules = getTeamSchedules(experts, allSchedules);
  const libraryAgents = libraryQuery.data
    ? unpaginate(libraryQuery.data, "agents")
    : [];
  const workflows = getAutopilotWorkflows(experts, libraryAgents, allSchedules);
  const skills = getAutopilotSkills(experts, skillsQuery.data ?? []);

  function refetch() {
    return Promise.all([
      expertsQuery.refetch(),
      schedulesQuery.refetch(),
      libraryQuery.refetch(),
      skillsQuery.refetch(),
    ]);
  }

  return {
    experts,
    schedules,
    workflows,
    skills,
    // Experts and skills wait for the workspace, and a query that waits
    // reports it isn't loading: pending covers that wait too.
    isLoading:
      expertsQuery.isPending ||
      schedulesQuery.isLoading ||
      libraryQuery.isLoading ||
      skillsQuery.isPending,
    isError: expertsQuery.isError || schedulesQuery.isError,
    refetch,
  };
}
