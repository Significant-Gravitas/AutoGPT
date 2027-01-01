"use client";

import { useExpertMap } from "@/app/(platform)/copilot/useExpertMap";
import {
  getGetV1ListUserApiKeysQueryKey,
  useGetV1ListUserApiKeys,
} from "@/app/api/__generated__/endpoints/api-keys/api-keys";
import { usePostV2LeaveWorkspace } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import {
  getTeamScopedQueryKey,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import { teamInSentence } from "../../../helpers";
import { firstName } from "../../../people";
import { useOwnExpertsHere } from "../../../useOwnExpertsHere";
import { useOwnWorkflowsHere } from "../../../useOwnWorkflowsHere";
import { useRefreshTeams } from "../../../useRefreshTeams";
import { useTeamChats } from "../../../useTeamChats";
import { useTeamFileCount } from "../../../useTeamFileCount";
import { useTeamRights } from "../../../useTeamRights";
import { line, withExperts } from "../../FateList/fates";
import {
  describeChats,
  describeExperts,
  describeFiles,
  describeOwnWorkflows,
} from "../helpers";

interface Args {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  isAlone: boolean;
  onBusy: (isBusy: boolean) => void;
  onLeft: () => void;
}

export function useLeaveQuestion({
  orgID,
  orgName,
  team,
  isAlone,
  onBusy,
  onLeft,
}: Args) {
  const refreshTeams = useRefreshTeams(orgID);
  const { userID, owner, isLoading: isOwnerLoading } = useTeamRights(orgID);
  const place = { orgID, teamID: team.id };
  const chats = useTeamChats(place);
  const files = useTeamFileCount(place);
  const own = useOwnExpertsHere(place);
  // With somebody else in the team, they take the person's own over.
  const ownWorkflows = useOwnWorkflowsHere({ ...place, isEnabled: isAlone });
  // Asked for across the organization: only a team admin may ask within the
  // team, and somebody who was one keeps the keys they made. Unread, the line
  // about keys shows anyway: no use in asking for long.
  const keys = useGetV1ListUserApiKeys({
    query: {
      select: okData,
      retry: false,
      queryKey: getTeamScopedQueryKey(
        getGetV1ListUserApiKeysQueryKey(),
        orgID,
        null,
      ),
    },
    request: getTenantRequestInit(orgID, null),
  });
  const { expertsById, hasExpertsLoaded, isExpertsError } = useExpertMap({
    organizationId: orgID,
    teamId: null,
  });

  const { mutateAsync: leaveTeam, isPending: isLeaving } =
    usePostV2LeaveWorkspace({
      mutation: {
        onError: (error) => {
          toast({
            title: "Couldn't leave the team",
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  async function leave() {
    onBusy(true);
    try {
      await leaveTeam({ orgId: orgID, wsId: team.id });
    } catch {
      // onError has told them; the dialog stays open to try again.
      return;
    } finally {
      onBusy(false);
    }
    toast({ title: `You left ${team.name}`, variant: "success" });
    onLeft();
    await refreshTeams(team.id);
  }

  const names = chats.chats.flatMap((chat) => {
    if (!chat.expert_id) return [AUTOPILOT_NAME];
    return expertsById.get(chat.expert_id)?.name ?? [];
  });
  // Fired experts go too. Nothing says in which team they were, so with any,
  // or when they can't be read, the list allows for some here.
  const mayHaveFired =
    isExpertsError ||
    [...expertsById.values()].some((expert) => expert.isArchived);

  function nameTaker() {
    if (!owner) return `${orgName}'s owner`;
    return owner.user_id === userID
      ? null
      : `${firstName(owner)}, who owns ${orgName}`;
  }

  return {
    // What couldn't be counted is deleted all the same.
    chats: chats.isError
      ? line("Your chats here", true)
      : line(describeChats(chats.total, names), chats.total > 0),
    files: files.isError
      ? line("Your files here, and their folders", true)
      : line(
          describeFiles(files.count, files.isMore),
          files.count > 0 || files.isMore,
        ),
    experts: own.isError
      ? { ...line("Your own experts here", true), detail: withExperts() }
      : describeExperts(
          own.experts.map((expert) => expert.name),
          mayHaveFired,
        ),
    mayHaveKeys:
      !keys.data ||
      keys.data.some(
        (key) =>
          key.team_id_restriction === team.id && key.status !== "REVOKED",
      ),
    ownWorkflows: isAlone
      ? describeOwnWorkflows({
          names: ownWorkflows.names,
          teamName: teamInSentence(team.name),
          taker: nameTaker(),
        })
      : null,
    isLoading:
      keys.isLoading ||
      ownWorkflows.isLoading ||
      chats.isLoading ||
      files.isLoading ||
      own.isLoading ||
      // Only then does the list say who takes over.
      (isAlone && isOwnerLoading) ||
      !hasExpertsLoaded,
    isLeaving,
    leave,
  };
}
