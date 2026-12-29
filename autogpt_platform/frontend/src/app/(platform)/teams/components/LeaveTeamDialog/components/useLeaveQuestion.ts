"use client";

import { useExpertMap } from "@/app/(platform)/copilot/useExpertMap";
import { useGetV1ListUserApiKeys } from "@/app/api/__generated__/endpoints/api-keys/api-keys";
import { usePostV2LeaveWorkspace } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import { joinNames } from "../../../people";
import { useOwnExpertsHere } from "../../../useOwnExpertsHere";
import { useRefreshTeams } from "../../../useRefreshTeams";
import { useTeamChats } from "../../../useTeamChats";
import { useTeamFileCount } from "../../../useTeamFileCount";
import type { CountedFate } from "../../FateList/fates";
import { describeChats, describeFiles } from "../helpers";

interface Args {
  orgID: string;
  team: TeamResponse;
  onBusy: (isBusy: boolean) => void;
  onLeft: () => void;
}

function line(text: string, isAny: boolean): CountedFate {
  return { text, mark: isAny ? "Deleted" : null };
}

export function useLeaveQuestion({ orgID, team, onBusy, onLeft }: Args) {
  const refreshTeams = useRefreshTeams(orgID);
  const place = { orgID, teamID: team.id };
  const chats = useTeamChats(place);
  const files = useTeamFileCount(place);
  const own = useOwnExpertsHere(place);
  // Unread, the line about keys shows anyway: no use in asking for long.
  const keys = useGetV1ListUserApiKeys({
    query: { select: okData, retry: false },
  });
  const { expertsById, hasExpertsLoaded } = useExpertMap({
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
  const expertNames = joinNames(own.experts.map((expert) => expert.name));

  return {
    // What couldn't be counted is deleted all the same.
    chats: chats.isError
      ? line("Your chats here", true)
      : line(describeChats(chats.total, names), chats.total > 0),
    files: files.isError
      ? line("Your files here", true)
      : line(
          describeFiles(files.count, files.isMore),
          files.count > 0 || files.isMore,
        ),
    experts: own.isError
      ? line("Your own experts here", true)
      : expertNames
        ? line(
            `${expertNames}, your own ${own.experts.length === 1 ? "expert" : "experts"} here`,
            true,
          )
        : line("No experts of your own here", false),
    mayHaveKeys:
      !keys.data ||
      keys.data.some(
        (key) => key.team_id_restriction === team.id && key.status === "ACTIVE",
      ),
    isLoading:
      keys.isLoading ||
      chats.isLoading ||
      files.isLoading ||
      own.isLoading ||
      !hasExpertsLoaded,
    isLeaving,
    leave,
  };
}
