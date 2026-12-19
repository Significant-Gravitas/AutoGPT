import {
  getGetExpertIdleInstructionQueryKey,
  useDeleteExpertIdleInstruction,
  useGetExpertIdleInstruction,
  usePauseExpertIdleInstruction,
  useResumeExpertIdleInstruction,
  useSetExpertIdleInstruction,
} from "@/app/api/__generated__/endpoints/experts/experts";
import { Expert } from "@/app/api/__generated__/models/expert";
import { okData } from "@/app/api/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";
import { FormEvent, useEffect, useState } from "react";

export const MIN_IDLE_MINUTES = 5;
export const MAX_IDLE_MINUTES = 10080;
export const DEFAULT_IDLE_MINUTES = 60;
export const MAX_COOLDOWN_MINUTES = 43200;
export const MAX_PROMPT_CHARS = 4000;

interface Args {
  expert: Expert;
}

function parseWhole(text: string): number | null {
  const trimmed = text.trim();
  if (!/^\d+$/.test(trimmed)) return null;
  return Number(trimmed);
}

export function useExpertIdleSection({ expert }: Args) {
  const queryClient = useQueryClient();
  const queryKey = getGetExpertIdleInstructionQueryKey(expert.id);

  const query = useGetExpertIdleInstruction(expert.id, {
    query: { select: (res) => okData(res) ?? null },
  });
  const saved = query.data ?? null;

  const [prompt, setPrompt] = useState("");
  const [workflowId, setWorkflowId] = useState("");
  const [idleMinutes, setIdleMinutes] = useState(String(DEFAULT_IDLE_MINUTES));
  const [cooldownMinutes, setCooldownMinutes] = useState("");

  // Show what is saved, and follow it after every save, pause or removal.
  const savedVersion = saved?.updated_at
    ? new Date(saved.updated_at).getTime()
    : null;
  useEffect(() => {
    setPrompt(saved?.prompt ?? "");
    setWorkflowId(saved?.workflow_id ?? "");
    setIdleMinutes(String(saved?.idle_minutes ?? DEFAULT_IDLE_MINUTES));
    setCooldownMinutes(
      saved?.cooldown_minutes != null ? String(saved.cooldown_minutes) : "",
    );
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- reset only when the saved version changes, not on every field of it
  }, [savedVersion, saved === null]);

  const idle = parseWhole(idleMinutes);
  const idleInvalid =
    idle === null || idle < MIN_IDLE_MINUTES || idle > MAX_IDLE_MINUTES;
  const cooldownText = cooldownMinutes.trim();
  const cooldown = cooldownText ? parseWhole(cooldownText) : null;
  const cooldownInvalid =
    cooldownText.length > 0 &&
    (cooldown === null || cooldown < 1 || cooldown > MAX_COOLDOWN_MINUTES);
  const hasPrompt = prompt.trim().length > 0;
  const hasAction = hasPrompt || workflowId.length > 0;
  const promptTooLong = prompt.length > MAX_PROMPT_CHARS;
  const canSave =
    hasAction && !idleInvalid && !cooldownInvalid && !promptTooLong;

  async function refresh(message: string) {
    await queryClient.invalidateQueries({ queryKey });
    toast({ title: message });
  }

  function fail(title: string) {
    toast({
      title,
      description: "Please try again.",
      variant: "destructive",
    });
  }

  const save = useSetExpertIdleInstruction({
    mutation: {
      onSuccess: () => refresh("Idle instructions saved"),
      onError: () => fail("Could not save the idle instructions"),
    },
  });
  const pause = usePauseExpertIdleInstruction({
    mutation: {
      onSuccess: () => refresh("Idle instructions paused"),
      onError: () => fail("Could not pause the idle instructions"),
    },
  });
  const resume = useResumeExpertIdleInstruction({
    mutation: {
      onSuccess: () => refresh("Idle instructions resumed"),
      onError: () => fail("Could not resume the idle instructions"),
    },
  });
  const remove = useDeleteExpertIdleInstruction({
    mutation: {
      onSuccess: () => refresh("Idle instructions removed"),
      onError: () => fail("Could not remove the idle instructions"),
    },
  });

  const isPending =
    save.isPending || pause.isPending || resume.isPending || remove.isPending;

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!canSave || idle === null || isPending) return;
    save.mutate({
      expertId: expert.id,
      data: {
        prompt: hasPrompt ? prompt.trim() : null,
        workflow_id: workflowId || null,
        idle_minutes: idle,
        cooldown_minutes: cooldownText ? cooldown : null,
        paused: saved?.paused ?? false,
      },
    });
  }

  return {
    saved,
    isLoading: query.isLoading,
    prompt,
    setPrompt,
    workflowId,
    setWorkflowId,
    idleMinutes,
    setIdleMinutes,
    cooldownMinutes,
    setCooldownMinutes,
    idleInvalid,
    cooldownInvalid,
    promptTooLong,
    canSave,
    isPending,
    isSaving: save.isPending,
    submit,
    pauseInstruction: () => pause.mutate({ expertId: expert.id }),
    resumeInstruction: () => resume.mutate({ expertId: expert.id }),
    removeInstruction: () => remove.mutate({ expertId: expert.id }),
  };
}
