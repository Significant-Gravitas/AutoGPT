import { type FormEvent, useState } from "react";

import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { toast } from "@/components/molecules/Toast/use-toast";

import { readZoned } from "../../dates";
import type { RoutineRequests } from "./useRoutineRequests";
import type { ShownRoutine } from "./useRoutinesTab";

interface Args {
  shown: ShownRoutine | null;
  timeZone: string;
  requests: RoutineRequests;
  onClose: () => void;
  onAdded: (routine: TeamExpertRoutine) => void;
  onNewNotice: (id: string, notice: string) => void;
}

export function useRoutineForm({
  shown,
  timeZone,
  requests,
  onClose,
  onAdded,
  onNewNotice,
}: Args) {
  const routine = shown?.routine ?? null;
  const [title, setTitle] = useState(routine?.title ?? "");
  const [prompt, setPrompt] = useState(routine?.prompt ?? "");
  // The picker can't show every time a routine may have, so an existing one
  // keeps its own until somebody asks for another.
  const [isTimeOpen, setIsTimeOpen] = useState(routine === null);
  const [isOnce, setIsOnce] = useState(!!routine?.run_at);
  const [cron, setCron] = useState("");
  const [at, setAt] = useState("");

  const runAt = isOnce && at ? readZoned(at, timeZone) : null;
  const hasTime = isOnce ? runAt !== null : cron !== "";
  const time = isOnce ? { run_at: runAt } : { crons: [cron] };
  const isPromptNew = prompt.trim() !== (routine?.prompt ?? "").trim();
  const isTitleNew = title.trim() !== (routine?.title ?? "").trim();
  const doesOther = isPromptNew || (isTimeOpen && hasTime);

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!routine) {
      const added = await requests.add({
        title: title.trim(),
        prompt: prompt.trim(),
        ...time,
      });
      if (added) onAdded(added);
      return;
    }
    const changed = await requests.change(routine, {
      ...(isTitleNew ? { title: title.trim() } : {}),
      ...(isPromptNew ? { prompt: prompt.trim() } : {}),
      ...(isTimeOpen ? time : {}),
    });
    if (!changed) return;
    // They became responsible for one that is on.
    if (changed.notice) return onNewNotice(routine.id, changed.notice);
    const isOnlyRenamed = routine.enabled && !doesOther;
    toast({
      title: "Saved",
      description: isOnlyRenamed
        ? "It has a new name and goes on as before, for whoever is responsible for it."
        : undefined,
      variant: "success",
    });
    onClose();
  }

  return {
    title,
    setTitle,
    prompt,
    setPrompt,
    isTimeOpen,
    openTime: () => setIsTimeOpen(true),
    keepTime: () => setIsTimeOpen(false),
    isOnce,
    setIsOnce,
    setCron,
    at,
    setAt,
    save,
    canSave:
      title.trim() !== "" &&
      prompt.trim() !== "" &&
      (!isTimeOpen || hasTime) &&
      (routine === null || isTitleNew || doesOther),
    /** It runs on somebody else's usage now, and would on theirs. */
    makesResponsible:
      doesOther && routine?.enabled === true && !shown?.isReaders,
  };
}
