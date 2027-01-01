import { type FormEvent, useState } from "react";

import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { toast } from "@/components/molecules/Toast/use-toast";

import { readZoned, sayLeftOut } from "@/services/experts/reader-dates";
import { useDraft } from "./useDraft";
import type { RoutineRequests } from "./useRoutineRequests";
import type { ShownRoutine } from "./useRoutinesTab";

interface Args {
  shown: ShownRoutine | null;
  timeZone: string;
  requests: RoutineRequests;
  onClose: () => void;
  onAdded: (routine: TeamExpertRoutine) => void;
  onNewNotice: (routine: TeamExpertRoutine, notice: string) => void;
}

export function useRoutineForm({
  shown,
  timeZone,
  requests,
  onClose,
  onAdded,
  onNewNotice,
}: Args) {
  // As it is now: somebody else may change it while the form is open.
  const routine = shown?.routine ?? null;
  const [openedOn] = useState(routine?.version);
  const title = useDraft(routine?.title ?? "");
  const prompt = useDraft(routine?.prompt ?? "");
  // The picker can't show every time a routine may have, so an existing one
  // keeps its own until somebody asks for another: then it is the time that the
  // other one is to replace.
  const [replaces, setReplaces] = useState<string | null>(
    routine === null ? "" : null,
  );
  const [isOnce, setIsOnce] = useState(!!routine?.run_at);
  const [cron, setCron] = useState("");
  const [at, setAt] = useState("");
  const [stops, setStops] = useState(0);

  const isTimeOpen = replaces !== null;
  const runAt = isOnce && at ? readZoned(at, timeZone) : null;
  const hasTime = isOnce ? runAt !== null : cron !== "";
  const time = isOnce ? { run_at: runAt } : { crons: [cron] };
  const doesOther = prompt.isNew() || (isTimeOpen && hasTime);
  const isTimeBehind =
    routine !== null && isTimeOpen && hasTime && timeOf(routine) !== replaces;

  /** Whether saving would do something that the form doesn't show yet. */
  function isNews(latest: TeamExpertRoutine, seen: TeamExpertRoutine) {
    return (
      (title.isBehind(latest.title) && latest.title !== seen.title) ||
      (prompt.isBehind(latest.prompt) && latest.prompt !== seen.prompt) ||
      (isTimeOpen && hasTime && timeOf(latest) !== timeOf(seen)) ||
      // It makes them responsible, for what the note says.
      (doesOther &&
        latest.enabled &&
        (!seen.enabled ||
          latest.responsible_user_id !== seen.responsible_user_id ||
          latest.notice !== seen.notice))
    );
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!routine) {
      const added = await requests.add({
        title: title.value.trim(),
        prompt: prompt.value.trim(),
        ...time,
      });
      if (added) onAdded(added);
      return;
    }
    // The server takes a change whatever it was written on, so look once more.
    const latest = await requests.readNow(routine.id);
    if (!latest) return;
    if (isNews(latest, routine)) return setStops((count) => count + 1);
    const isPromptNew = prompt.isNew(latest.prompt);
    const changed = await requests.change(latest, {
      ...(title.isNew(latest.title) ? { title: title.value.trim() } : {}),
      ...(isPromptNew ? { prompt: prompt.value.trim() } : {}),
      ...(isTimeOpen ? time : {}),
    });
    if (!changed) return;
    // They became responsible for one that is on.
    if (changed.notice) {
      return onNewNotice(changed.routine, changed.notice);
    }
    const isOnlyRenamed = latest.enabled && !isPromptNew && !isTimeOpen;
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
    title: title.value,
    setTitle: title.setValue,
    prompt: prompt.value,
    setPrompt: prompt.setValue,
    /** What somebody else has saved in a field that was typed in here. */
    newerTitle: routine && title.isBehind() ? routine.title : null,
    newerPrompt: routine && prompt.isBehind() ? routine.prompt : null,
    /** Over the fields, once somebody else has changed the routine. */
    change: routine && {
      line: sayChange({
        isOther: routine.version !== openedOn,
        isTextBehind: title.isBehind() || prompt.isBehind(),
        isTimeBehind,
      }),
      /** How often that kept a save back: it comes into sight then. */
      stops,
    },
    isTimeOpen,
    openTime: () => setReplaces(routine ? timeOf(routine) : ""),
    keepTime: () => setReplaces(null),
    isOnce,
    setIsOnce,
    setCron,
    at,
    setAt,
    timeError: isOnce ? sayLeftOut(at, timeZone) : null,
    save,
    canSave:
      title.value.trim() !== "" &&
      prompt.value.trim() !== "" &&
      (!isTimeOpen || hasTime) &&
      (routine === null || title.isNew() || doesOther),
    /** It runs on somebody else's usage now, and would on theirs. */
    makesResponsible:
      doesOther && routine?.enabled === true && !shown?.isReaders,
  };
}

function timeOf({ crons, timezone, run_at }: TeamExpertRoutine) {
  return JSON.stringify([crons, timezone, run_at]);
}

interface Change {
  isOther: boolean;
  isTextBehind: boolean;
  isTimeBehind: boolean;
}

function sayChange({ isOther, isTextBehind, isTimeBehind }: Change) {
  if (!isOther) return null;
  const changed = "It has changed since you opened this.";
  if (isTextBehind) {
    const what = isTimeBehind ? "text and time" : "text";
    return `${changed} Saving replaces the newer ${what} with yours. Canceling throws your text away.`;
  }
  return isTimeBehind
    ? `${changed} Saving replaces the newer time with yours. Canceling keeps the newer one.`
    : `${changed} Here is how it is now.`;
}
