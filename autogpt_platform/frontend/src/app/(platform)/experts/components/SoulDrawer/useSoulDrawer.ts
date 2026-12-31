import { getGetExpertQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import { useUpdateExpertSoul } from "@/services/experts/scoped-mutations";
import { Expert } from "@/app/api/__generated__/models/expert";
import { ExpertSoulUpdate } from "@/app/api/__generated__/models/expertSoulUpdate";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import { useQueryClient } from "@tanstack/react-query";
import { FormEvent, useEffect, useRef, useState } from "react";

interface Args {
  expert: Expert | null;
  onClose: () => void;
}

const EMPTY_SOUL: ExpertSoulUpdate = {
  name: "",
  identity: "",
  voice_preferences: "",
  boundaries: "",
};

export function useSoulDrawer({ expert, onClose }: Args) {
  const queryClient = useQueryClient();
  const [soul, setSoul] = useState<ExpertSoulUpdate>(() =>
    expert ? soulFromExpert(expert) : EMPTY_SOUL,
  );
  // What stands in the fields by the time a save is done.
  const latest = useRef(soul);
  const { mutateAsync: updateSoul, isPending } = useUpdateExpertSoul();
  // Each opening is a drawer of its own: one that was closed while it saved must
  // not close the next.
  const isCurrent = useRef(true);
  useEffect(() => {
    isCurrent.current = true;
    return () => {
      isCurrent.current = false;
    };
  }, []);

  function updateField(field: keyof ExpertSoulUpdate, value: string) {
    latest.current = { ...latest.current, [field]: value };
    setSoul(latest.current);
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!expert) return;

    try {
      await updateSoul({ expertId: expert.id, data: soul });
      await Promise.all([
        invalidateExpertRosterQueries(queryClient),
        queryClient.invalidateQueries({
          queryKey: getGetExpertQueryKey(expert.id),
        }),
      ]);
      toast({ title: "Soul saved", variant: "success" });
      // It stays open for what was typed since.
      if (isCurrent.current && isSameSoul(latest.current, soul)) onClose();
    } catch {
      toast({
        title: "Couldn't save Soul",
        description: isCurrent.current
          ? "Your edits are still here. Please try again."
          : `Your changes weren't saved. Open ${expert.name}'s Soul to try again.`,
        variant: "destructive",
      });
    }
  }

  return {
    soul,
    updateField,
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

function soulFromExpert(expert: Expert): ExpertSoulUpdate {
  return {
    name: expert.name,
    identity: expert.identity,
    voice_preferences: expert.voice_preferences,
    boundaries: expert.boundaries,
  };
}
