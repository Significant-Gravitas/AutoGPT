import { type FormEvent, useState } from "react";

import type { TeamExpertRoutine } from "@/app/api/__generated__/models/teamExpertRoutine";
import { toast } from "@/components/molecules/Toast/use-toast";

import { writeZoned } from "@/services/experts/reader-dates";
import { checkTime } from "@/services/experts/useNewTime";
import { toPickerCron } from "./picker-cron";
import { useDraft } from "./useDraft";
import type { RoutineRequests } from "./useRoutineRequests";
import type { ShownRoutine } from "./useRoutinesTab";

interface Args {
  shown: ShownRoutine | null;
  /** The reader's. Null until it is known: until then no time can be set. */
  timeZone: string | null;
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
  // The time keeps out of sight until somebody asks for another. This is the
  // routine as it was then, whose time the other one is to replace.
  const [opened, setOpened] = useState<{
    routine: TeamExpertRoutine | null;
  } | null>(routine === null ? { routine: null } : null);
  const [isOnce, setIsOnce] = useState(!!routine?.run_at);
  const [cron, setCron] = useState("");
  // Null until one is picked.
  const [pickedAt, setPickedAt] = useState<string | null>(null);
  const [openedTerms] = useState(routine && termsOf(routine));
  // What the last press was kept back for, and how often one was.
  const [warnedOf, setWarnedOf] = useState<string | null>(null);
  const [stops, setStops] = useState(0);

  const isTimeOpen = opened !== null;
  const old = opened?.routine ?? null;
  const oldCron = old && timeZone ? toPickerCron(old, timeZone) : null;
  const oldAt =
    old?.run_at && timeZone ? writeZoned(new Date(old.run_at), timeZone) : "";
  const at = pickedAt ?? oldAt;
  // The picker begins at the time the routine has: looking changes nothing.
  const isOldTime =
    old !== null &&
    isOnce === !!old.run_at &&
    (isOnce ? at === oldAt : cron === oldCron);
  const once = isOnce && timeZone !== null ? checkTime(at, timeZone) : {};
  const hasTime =
    timeZone !== null && (isOnce ? once.time !== undefined : cron !== "");
  const isTimeNew = isTimeOpen && !isOldTime && hasTime;
  const time = isOnce ? { run_at: once.time } : { crons: [cron] };
  const doesOther = prompt.isNew() || isTimeNew;
  const isTimeBehind =
    routine !== null &&
    old !== null &&
    isTimeNew &&
    timeOf(routine) !== timeOf(old);

  /** What saving would do that they haven't agreed to: replace something newer
   *  than what they wrote on, or make them responsible for other terms than they
   *  opened it with. Null for nothing. The first press only leads to it, and the
   *  next one agrees to just that. */
  function warnOf(latest: TeamExpertRoutine) {
    const isTimeNewer =
      isTimeNew && old !== null && timeOf(latest) !== timeOf(old);
    const areTermsNew =
      doesOther && latest.enabled && termsOf(latest) !== openedTerms;
    const warning = [
      title.isBehind(latest.title) ? latest.title : null,
      prompt.isBehind(latest.prompt) ? latest.prompt : null,
      isTimeNewer ? timeOf(latest) : null,
      areTermsNew ? termsOf(latest) : null,
    ];
    return warning.some((part) => part !== null)
      ? JSON.stringify(warning)
      : null;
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
    const warning = warnOf(latest);
    if (warning !== null && warning !== warnedOf) {
      setWarnedOf(warning);
      setStops((count) => count + 1);
      return;
    }
    const isPromptNew = prompt.isNew(latest.prompt);
    const changed = await requests.change(latest, {
      ...(title.isNew(latest.title) ? { title: title.value.trim() } : {}),
      ...(isPromptNew ? { prompt: prompt.value.trim() } : {}),
      ...(isTimeNew ? time : {}),
    });
    if (!changed) return;
    // They became responsible for one that is on.
    if (changed.notice) {
      return onNewNotice(changed.routine, changed.notice);
    }
    const isOnlyRenamed = latest.enabled && !isPromptNew && !isTimeNew;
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
    openTime: () => {
      setOpened({ routine });
      setIsOnce(!!routine?.run_at);
    },
    keepTime: () => {
      setOpened(null);
      setIsOnce(!!routine?.run_at);
      setPickedAt(null);
    },
    isOnce,
    setIsOnce,
    oldCron,
    setCron,
    at,
    setAt: setPickedAt,
    timeError: isOldTime ? undefined : once.error,
    save,
    canSave:
      title.value.trim() !== "" &&
      prompt.value.trim() !== "" &&
      (!isTimeOpen || isOldTime || hasTime) &&
      (routine === null || title.isNew() || doesOther),
    /** It runs on somebody else's usage now, and would on theirs. */
    makesResponsible:
      doesOther && routine?.enabled === true && !shown?.isReaders,
  };
}

function timeOf({ crons, timezone, run_at }: TeamExpertRoutine) {
  return JSON.stringify([crons, timezone, run_at]);
}

function termsOf(routine: TeamExpertRoutine) {
  const { enabled, responsible_user_id, notice } = routine;
  return JSON.stringify([enabled, responsible_user_id, notice]);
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
