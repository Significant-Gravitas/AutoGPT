"use client";

import { okData } from "@/app/api/helpers";
import { useListExperts } from "@/services/experts/scoped-queries";

interface Args {
  orgID: string;
  teamID: string;
}

/** The person's own experts that work in this team. An expert's chats are kept
 *  in the expert's own team, so a chat with any other wouldn't be here. */
export function useOwnExpertsHere({ orgID, teamID }: Args) {
  const query = useListExperts({ query: { select: okData } }, undefined, {
    organizationId: orgID,
    teamId: null,
  });
  const experts = (query.data ?? [])
    .filter((expert) => !expert.is_archived && expert.team_id === teamID)
    .map((expert) => ({
      id: expert.id,
      name: expert.name,
      avatarUrl: expert.avatar_url,
      color: expert.color ?? null,
      role: expert.role,
      jobTitle: expert.job_title ?? null,
    }));

  return {
    experts,
    isLoading: query.isLoading,
    isError: query.isError,
    refetch: query.refetch,
  };
}

export type OwnExpert = ReturnType<typeof useOwnExpertsHere>["experts"][number];
