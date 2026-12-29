"use client";

import { useState } from "react";

import {
  resolveExpertIdentity,
  useExpertMap,
} from "@/app/(platform)/copilot/useExpertMap";
import type { SessionSummaryResponse } from "@/app/api/__generated__/models/sessionSummaryResponse";
import { useNowMinute } from "@/hooks/useNowMinute";

import { useOwnExpertsHere } from "../../../../../useOwnExpertsHere";
import { useTeamChats } from "../../../../../useTeamChats";
import { useTeamFileCount } from "../../../../../useTeamFileCount";
import { CHATS_SHOWN } from "../../helpers";

interface Args {
  orgID: string;
  teamID: string;
}

export function useOnlyYouBox({ orgID, teamID }: Args) {
  const now = useNowMinute();
  const [showsAll, setShowsAll] = useState(false);
  const chats = useTeamChats({ orgID, teamID });
  const files = useTeamFileCount({ orgID, teamID });
  const { experts: ownExperts } = useOwnExpertsHere({ orgID, teamID });
  const experts = useExpertMap({ organizationId: orgID, teamId: null });

  const hasMoreToShow = !showsAll && chats.chats.length > CHATS_SHOWN;

  function expertOf(session: SessionSummaryResponse) {
    if (!session.expert_id) return null;
    // Undefined until the experts load.
    return (
      resolveExpertIdentity(session.expert_id, experts.expertsById, {
        settled: experts.hasExpertsLoaded,
        errored: experts.hasExpertsErrored,
      }) ?? undefined
    );
  }

  return {
    now,
    ownExperts,
    expertOf,
    chats: showsAll ? chats.chats : chats.chats.slice(0, CHATS_SHOWN),
    total: chats.total,
    hasMoreToShow,
    // Past what one request returns, the sidebar has the rest.
    hasOlder: !hasMoreToShow && chats.hasOlder,
    showAll: () => setShowsAll(true),
    files,
    isLoading: chats.isLoading || files.isLoading,
    isChatsError: chats.isError,
    refetchChats: chats.refetch,
  };
}
