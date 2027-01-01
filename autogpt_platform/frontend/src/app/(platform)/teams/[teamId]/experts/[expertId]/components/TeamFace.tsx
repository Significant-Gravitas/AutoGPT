import { useUpdateTeamExpertAvatar } from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { getExpertTopicHex } from "@/components/molecules/ExpertAvatar/colors";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { BuiltInAvatarPicker } from "@/components/molecules/ExpertAvatarPicker/BuiltInAvatarPicker";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

interface Props {
  expert: TeamExpert;
  teamName: string;
  canChange: boolean;
}

/** The expert's face. Who manages the team's experts can give it another. */
export function TeamFace({ expert, teamName, canChange }: Props) {
  const queryClient = useQueryClient();
  const [isOpen, setIsOpen] = useState(false);
  const { mutate, isPending } = useUpdateTeamExpertAvatar({
    request: getTenantRequestInit(expert.organization_id, null),
    mutation: {
      onSuccess: async () => {
        await invalidateTeamExpert(queryClient, expert);
        setIsOpen(false);
        toast({ title: "Avatar updated", variant: "success" });
      },
      onError: () => {
        toast({
          title: "Could not update avatar",
          description: "Your current avatar is unchanged. Try again.",
          variant: "destructive",
        });
      },
    },
  });
  const face = (
    <ExpertAvatar
      name={expert.name}
      avatarUrl={expert.avatar_url}
      size={96}
      // oxlint-disable-next-line design-system/no-restyle -- ExpertAvatar has no bordered variant
      className="rounded-full border border-border-base ring-4 ring-canvas"
      backgroundColor={getExpertTopicHex({
        avatarUrl: expert.avatar_url,
        categories: expert.categories,
        role: expert.role,
      })}
    />
  );
  if (!canChange) return face;

  return (
    <>
      <button
        type="button"
        onClick={() => setIsOpen(true)}
        aria-label={`Change ${expert.name}'s appearance`}
        className="size-24 shrink-0 rounded-full focus-visible:ring-2 focus-visible:ring-focus"
      >
        {face}
      </button>
      <Dialog
        title={`Change ${expert.name}'s avatar`}
        controlled={{ isOpen, set: setIsOpen }}
      >
        <Dialog.Content>
          <BuiltInAvatarPicker
            name={expert.name}
            categories={expert.categories}
            avatarUrl={expert.avatar_url}
            note={`A team's expert uses one of our pictures, so everyone in ${nameInSentence(teamName)} sees the same face.`}
            isSaving={isPending}
            onPick={(url) =>
              mutate({
                orgId: expert.organization_id,
                wsId: expert.team_id,
                expertId: expert.id,
                data: { avatar_url: url },
              })
            }
          />
        </Dialog.Content>
      </Dialog>
    </>
  );
}
