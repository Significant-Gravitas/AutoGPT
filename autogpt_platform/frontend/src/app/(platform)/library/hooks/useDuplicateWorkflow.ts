"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import {
  getGetV2ListLibraryAgentsQueryKey,
  postV2ForkLibraryAgent,
} from "@/app/api/__generated__/endpoints/library/library";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { getDoneMessage } from "@/components/contextual/TeamPicker/teamActions";
import { getWorkPlace } from "@/components/contextual/TeamPicker/workPlace";
import { useToast } from "@/components/molecules/Toast/use-toast";

interface Args {
  agent: LibraryAgent;
  /** Whether the person picked where the copy goes, so the message names it. */
  asksForTeam: boolean;
  /** On a team's own page, that team. */
  pageTeamId?: string;
}

/** Makes a copy of a workflow, and says so or why not. */
export function useDuplicateWorkflow({ agent, asksForTeam, pageTeamId }: Args) {
  const { toast } = useToast();
  const queryClient = useQueryClient();
  const [isDuplicating, setIsDuplicating] = useState(false);

  /** `request` names the place the copy goes to. Whether it was made. */
  async function duplicate(request: RequestInit) {
    if (!agent.id) return false;

    setIsDuplicating(true);
    try {
      const result = await postV2ForkLibraryAgent(agent.id, request);
      if (result.status !== 200) return false;

      await queryClient.refetchQueries({
        queryKey: getGetV2ListLibraryAgentsQueryKey(),
      });
      const place = asksForTeam ? getWorkPlace(result.data) : null;
      // As the other forms on a team's page do, but once it is used.
      if (place?.team && pageTeamId) {
        setLastUsedTeam(place.team.orgId, place.team.id);
      }
      toast({
        title: place
          ? getDoneMessage("Duplicated", place)
          : "Workflow duplicated",
        description: `${result.data.name} has been created.`,
      });
      return true;
    } catch (error: unknown) {
      toast({
        title: "Failed to duplicate workflow",
        description:
          error instanceof Error
            ? error.message
            : "An unexpected error occurred.",
        variant: "destructive",
      });
      return false;
    } finally {
      setIsDuplicating(false);
    }
  }

  return { duplicate, isDuplicating };
}
