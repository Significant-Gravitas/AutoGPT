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
import { FormEvent, useState } from "react";
import { getErrorMessage } from "@/lib/mcp-errors";

export const MIN_IDLE_MINUTES = 5;
export const MAX_IDLE_MINUTES = 10080;
export const DEFAULT_IDLE_MINUTES = 60;
export const MAX_COOLDOWN_MINUTES = 43200;
export const MAX_PROMPT_CHARS = 4000;

// Matches the API: 0 is Monday, 6 is Sunday.
export const WEEKDAYS = [
  { value: 0, label: "Mon" },
  { value: 1, label: "Tue" },
  { value: 2, label: "Wed" },
  { value: 3, label: "Thu" },
  { value: 4, label: "Fri" },
  { value: 5, label: "Sat" },
  { value: 6, label: "Sun" },
];

function browserTimezone(): string {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
  } catch {
    return "UTC";
  }
}

export function timezoneOptions(current: string): string[] {
  let zones: string[] = [];
  try {
    zones = Intl.supportedValuesOf("timeZone");
  } catch {
    zones = [];
  }
  const all = new Set<string>(["UTC", ...zones]);
  all.add(current);
  return Array.from(all).sort();
}

// "HH:MM" to minutes after midnight, and back. Empty means not set.
function timeToMinutes(text: string): number | null {
  const match = /^(\d{1,2}):(\d{2})$/.exec(text.trim());
  if (!match) return null;
  const hours = Number(match[1]);
  const minutes = Number(match[2]);
  if (hours > 23 || minutes > 59) return null;
  return hours * 60 + minutes;
}

function minutesToTime(minutes: number | null | undefined): string {
  if (minutes == null) return "";
  const h = String(Math.floor(minutes / 60)).padStart(2, "0");
  const m = String(minutes % 60).padStart(2, "0");
  return `${h}:${m}`;
}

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
  const [countAutomation, setCountAutomation] = useState(false);
  const [activeDays, setActiveDays] = useState<number[]>([]);
  const [startTime, setStartTime] = useState("");
  const [endTime, setEndTime] = useState("");
  const [timezone, setTimezone] = useState(browserTimezone);
  const [useServices, setUseServices] = useState(false);
  const [shownVersion, setShownVersion] = useState<string | null>(null);

  // Show what is saved, and follow it after every save, pause or removal.
  // Bookkeeping such as last_skip_reason also bumps updated_at, and must not
  // wipe a draft the owner has not saved.
  const savedVersion = saved
    ? [
        saved.prompt,
        saved.workflow_id,
        saved.idle_minutes,
        saved.cooldown_minutes,
        saved.count_automation_activity,
        saved.active_days,
        saved.active_start_minute,
        saved.active_end_minute,
        saved.active_timezone,
        saved.use_connected_services,
        saved.paused,
      ].join("|")
    : null;
  // Adjusted while rendering, so the fields never show a stale draft for a frame.
  if (shownVersion !== savedVersion) {
    setShownVersion(savedVersion);
    setUseServices(saved?.use_connected_services ?? false);
    setPrompt(saved?.prompt ?? "");
    setWorkflowId(saved?.workflow_id ?? "");
    setIdleMinutes(String(saved?.idle_minutes ?? DEFAULT_IDLE_MINUTES));
    setCooldownMinutes(
      saved?.cooldown_minutes != null ? String(saved.cooldown_minutes) : "",
    );
    setCountAutomation(saved?.count_automation_activity ?? false);
    setActiveDays(saved?.active_days ?? []);
    setStartTime(minutesToTime(saved?.active_start_minute));
    setEndTime(minutesToTime(saved?.active_end_minute));
    setTimezone(saved?.active_timezone || browserTimezone());
  }

  const idle = parseWhole(idleMinutes);
  const idleInvalid =
    idle === null || idle < MIN_IDLE_MINUTES || idle > MAX_IDLE_MINUTES;
  const cooldownText = cooldownMinutes.trim();
  const cooldown = cooldownText ? parseWhole(cooldownText) : null;
  const cooldownInvalid =
    cooldownText.length > 0 &&
    (cooldown === null ||
      cooldown < MIN_IDLE_MINUTES ||
      cooldown > MAX_COOLDOWN_MINUTES);
  const hasPrompt = prompt.trim().length > 0;
  const hasAction = hasPrompt || workflowId.length > 0;
  const promptTooLong = prompt.length > MAX_PROMPT_CHARS;
  const needsServices = workflowId.length > 0 && !useServices;
  const start = timeToMinutes(startTime);
  const end = timeToMinutes(endTime);
  const startText = startTime.trim();
  const endText = endTime.trim();
  const hoursError =
    startText.length > 0 !== endText.length > 0 ||
    (startText.length > 0 && (start === null || end === null)) ||
    (start !== null && start === end)
      ? "Set both a start and an end time, and make them different, or clear both."
      : undefined;
  // A failed load leaves nothing to compare with, so saving then could
  // silently replace instructions that already exist. A successful empty
  // answer (no instructions yet) still allows creating one.
  const canSave =
    query.isSuccess &&
    hasAction &&
    !idleInvalid &&
    !cooldownInvalid &&
    !promptTooLong &&
    !hoursError &&
    !needsServices;

  function toggleDay(day: number) {
    setActiveDays((current) =>
      current.includes(day)
        ? current.filter((d) => d !== day)
        : [...current, day].sort(),
    );
  }

  async function refresh(message: string) {
    await queryClient.invalidateQueries({ queryKey });
    toast({ title: message });
  }

  function fail(title: string, error?: unknown) {
    toast({
      title,
      // The server says why a plan refusal or a missing workflow cannot work
      // on a retry; "Please try again." is only the fallback.
      description: getErrorMessage(error, "Please try again."),
      variant: "destructive",
    });
  }

  const save = useSetExpertIdleInstruction({
    mutation: {
      onSuccess: () => refresh("Idle instructions saved"),
      onError: (error) => fail("Could not save the idle instructions", error),
    },
  });
  const pause = usePauseExpertIdleInstruction({
    mutation: {
      onSuccess: () => refresh("Idle instructions paused"),
      onError: (error) => fail("Could not pause the idle instructions", error),
    },
  });
  const resume = useResumeExpertIdleInstruction({
    mutation: {
      onSuccess: () => refresh("Idle instructions resumed"),
      onError: (error) => fail("Could not resume the idle instructions", error),
    },
  });
  const remove = useDeleteExpertIdleInstruction({
    mutation: {
      onSuccess: () => refresh("Idle instructions removed"),
      onError: (error) => fail("Could not remove the idle instructions", error),
    },
  });

  const isPending =
    save.isPending || pause.isPending || resume.isPending || remove.isPending;

  function submit(event: FormEvent) {
    event.preventDefault();
    if (!canSave || idle === null || isPending) return;
    const limited = activeDays.length > 0 || start !== null;
    save.mutate({
      expertId: expert.id,
      data: {
        prompt: hasPrompt ? prompt.trim() : null,
        workflow_id: workflowId || null,
        idle_minutes: idle,
        cooldown_minutes: cooldownText ? cooldown : null,
        paused: saved?.paused ?? false,
        count_automation_activity: countAutomation,
        use_connected_services: useServices,
        active_days: activeDays,
        active_start_minute: start,
        active_end_minute: end,
        active_timezone: limited ? timezone : null,
      },
    });
  }

  return {
    saved,
    isLoading: query.isLoading,
    loadFailed: query.isError,
    isRetrying: query.isFetching,
    retryLoad: () => void query.refetch(),
    prompt,
    setPrompt,
    workflowId,
    setWorkflowId,
    idleMinutes,
    setIdleMinutes,
    cooldownMinutes,
    setCooldownMinutes,
    countAutomation,
    setCountAutomation,
    activeDays,
    toggleDay,
    startTime,
    setStartTime,
    endTime,
    setEndTime,
    timezone,
    setTimezone,
    hoursError,
    idleInvalid,
    cooldownInvalid,
    promptTooLong,
    useServices,
    setUseServices,
    needsServices,
    canSave,
    isPending,
    isSaving: save.isPending,
    submit,
    pauseInstruction: () => pause.mutate({ expertId: expert.id }),
    resumeInstruction: () => resume.mutate({ expertId: expert.id }),
    removeInstruction: () => remove.mutate({ expertId: expert.id }),
  };
}
