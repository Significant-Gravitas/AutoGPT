import { useUpdateTeamExpertProfile } from "@/app/api/__generated__/endpoints/experts/experts";
import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";
import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useState } from "react";

interface Args {
  expert: TeamExpert;
  onClose: () => void;
}

export function useTeamSoul({ expert, onClose }: Args) {
  const queryClient = useQueryClient();
  const [soul, setSoul] = useState<ExpertSoulUpdate>({
    name: expert.name,
    identity: expert.identity,
    voice_preferences: expert.voice_preferences,
    boundaries: expert.boundaries,
  });
  const { mutateAsync, isPending } = useUpdateTeamExpertProfile({
    request: getTenantRequestInit(expert.organization_id, null),
  });

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    try {
      await mutateAsync({
        orgId: expert.organization_id,
        wsId: expert.team_id,
        expertId: expert.id,
        data: soul,
      });
      await invalidateTeamExpert(queryClient, expert);
      toast({ title: "Soul saved", variant: "success" });
      onClose();
    } catch {
      toast({
        title: "Couldn't save Soul",
        description: "Your edits are still here. Please try again.",
        variant: "destructive",
      });
    }
  }

  return {
    soul,
    updateField: (field: keyof ExpertSoulUpdate, value: string) =>
      setSoul((current) => ({ ...current, [field]: value })),
    save,
    isPending,
    canSave: Boolean(soul.name.trim() && soul.identity.trim()),
  };
}
