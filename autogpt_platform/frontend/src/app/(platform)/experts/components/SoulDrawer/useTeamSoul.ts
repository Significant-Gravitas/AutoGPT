import { useUpdateTeamExpertProfile } from "@/app/api/__generated__/endpoints/experts/experts";
import type { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateTeamExpert } from "@/services/experts/invalidate-team-experts";
import { useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useEffect, useRef, useState } from "react";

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
  // What stands in the fields by the time a save is done.
  const latest = useRef(soul);
  // Closed while it saved, another Soul may be open by the time it is done.
  const isOpen = useRef(true);
  useEffect(() => {
    isOpen.current = true;
    return () => {
      isOpen.current = false;
    };
  }, []);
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
      // It stays open for what was typed since.
      if (isOpen.current && isSameSoul(latest.current, soul)) onClose();
    } catch {
      toast({
        title: "Couldn't save Soul",
        description: isOpen.current
          ? "Your edits are still here. Please try again."
          : `Your changes weren't saved. Open ${expert.name}'s Soul to try again.`,
        variant: "destructive",
      });
    }
  }

  return {
    soul,
    updateField: (field: keyof ExpertSoulUpdate, value: string) => {
      latest.current = { ...latest.current, [field]: value };
      setSoul(latest.current);
    },
    save,
    isPending,
    canSave: Boolean(soul.name.trim() && soul.identity.trim()),
  };
}

function isSameSoul(one: ExpertSoulUpdate, other: ExpertSoulUpdate) {
  return (
    one.name === other.name &&
    one.identity === other.identity &&
    one.voice_preferences === other.voice_preferences &&
    one.boundaries === other.boundaries
  );
}
