"use client";

import {
  Chatting01Icon,
  Clock01Icon,
  Folder01Icon,
  PlayCircleIcon,
  UserStar01Icon,
  WorkflowIcon,
} from "@hugeicons/core-free-icons";

import { useDeleteV2RemoveMemberFromWorkspace } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { toast } from "@/components/molecules/Toast/use-toast";

import { FateList } from "../../../../../components/FateList/FateList";
import { teamInSentence } from "../../../../../helpers";
import { firstName } from "../../../../../people";
import { useRefreshTeams } from "../../../../../useRefreshTeams";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  member: TeamMemberResponse;
  onClose: () => void;
}

/** What removing someone from a team deletes and what the team keeps. The
 *  lines follow the server's own removal (`member_removal.py`). */
export function RemovePersonDialog({
  orgID,
  orgName,
  team,
  member,
  onClose,
}: Props) {
  const refreshTeams = useRefreshTeams(orgID);
  const { mutateAsync: removeMember, isPending: isRemoving } =
    useDeleteV2RemoveMemberFromWorkspace({
      mutation: {
        onError: (error) => {
          toast({
            title: "Failed to remove member",
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
      request: getTenantRequestInit(orgID, null),
    });
  const first = firstName(member);
  const teamName = teamInSentence(team.name);

  async function handleRemove() {
    try {
      await removeMember({ orgId: orgID, wsId: team.id, uid: member.user_id });
    } catch {
      // onError has told them; the dialog stays open to try again.
      return;
    }
    toast({ title: `Removed ${first} from ${teamName}`, variant: "success" });
    onClose();
    await refreshTeams(team.id);
  }

  return (
    <Dialog
      title={`Remove ${first} from ${teamName}?`}
      styling={{ maxWidth: "30rem" }}
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open && !isRemoving) onClose();
        },
      }}
    >
      <Dialog.Content>
        <Text variant="body" tone="secondary">
          {first} stays at {orgName} and in their other teams. Here is what
          happens to what {first} has in {teamName}.
        </Text>
        <FateList
          fates={[
            {
              icon: Chatting01Icon,
              text: `${first}'s chats here`,
              mark: "Deleted",
            },
            {
              icon: Folder01Icon,
              text: `${first}'s files here`,
              mark: "Deleted",
            },
            {
              icon: Clock01Icon,
              text: `Schedules on ${teamName}'s workflows`,
              mark: "Deleted",
            },
            {
              icon: Clock01Icon,
              text: `Schedules only ${first} uses`,
              mark: "Deleted",
            },
            {
              icon: PlayCircleIcon,
              text: `${first}'s runs here`,
              mark: "Deleted",
            },
            {
              // Nobody else is told whether they have any.
              icon: UserStar01Icon,
              text: `${first}'s own experts here`,
              mark: "Deleted",
            },
            {
              icon: WorkflowIcon,
              text: `Workflows ${first} made in ${teamName}`,
              mark: "Kept",
              detail: "They stay with the team",
            },
          ]}
        />
        <Text variant="small" tone="muted">
          Nobody is sent an email. This can&apos;t be undone.
        </Text>
        <div className="flex flex-col-reverse gap-2 pt-5 lg:flex-row lg:justify-end lg:gap-3">
          <Button
            variant="secondary"
            size="small"
            disabled={isRemoving}
            onClick={onClose}
          >
            Keep {first}
          </Button>
          <Button
            variant="destructive"
            size="small"
            loading={isRemoving}
            onClick={() => void handleRemove()}
          >
            Remove {first}
          </Button>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
