import { useEffect, useState } from "react";
import {
  type CronFrequency,
  describeHourlyMinuteStep,
  isUnevenMinuteStep,
  makeCronExpression,
  parseCustomInterval,
  parseMinuteInterval,
} from "@/lib/cron-expression-utils";
import type { CustomIntervalDraft } from "./useCustomIntervalField";

interface ScheduleDraft {
  frequency: CronFrequency;
  selectedMinute: string;
  selectedTime: string;
  selectedWeekDays: number[];
  selectedMonthDays: number[];
  selectedMonths: number[];
  customInterval: CustomIntervalDraft;
  savedExpression: string;
  savedLabel: string;
}

function initialSchedule(expression = "") {
  const draft: ScheduleDraft = {
    frequency: "daily",
    selectedMinute: "0",
    selectedTime: "09:00",
    selectedWeekDays: [],
    selectedMonthDays: [],
    selectedMonths: [],
    customInterval: { unit: "minutes", value: "1" },
    savedExpression: expression,
    savedLabel: expression,
  };
  if (!expression) return draft;

  const elapsed = parseMinuteInterval(expression);
  if (elapsed) {
    draft.frequency = "custom";
    draft.customInterval = {
      unit: "minutes",
      value: elapsed,
      fixedMinutes: true,
    };
    return draft;
  }

  draft.frequency = "saved";
  const fields = expression.trim().split(/\s+/);
  if (fields.length !== 5) return draft;
  const [minute, hour, day, month, weekday] = fields;

  if (day === "*" && month === "*" && weekday === "*" && hour === "*") {
    const step = /^\*\/(\d+)$/.exec(minute)?.[1];
    if (step) {
      draft.customInterval = { unit: "minutes", value: step };
      if (isUnevenMinuteStep(Number(step))) {
        draft.savedLabel = describeHourlyMinuteStep(Number(step));
      } else {
        draft.frequency = "custom";
      }
    } else if (minute === "*") {
      draft.frequency = "every minute";
    } else if (["0", "15", "30", "45"].includes(minute)) {
      draft.frequency = "hourly";
      draft.selectedMinute = minute;
    }
    return draft;
  }

  if (minute === "0" && day === "*" && month === "*" && weekday === "*") {
    const step = /^\*\/(\d+)$/.exec(hour)?.[1];
    if (step) {
      draft.frequency = "custom";
      draft.customInterval = { unit: "hours", value: step };
      return draft;
    }
  }

  if (!/^\d{1,2}$/.test(minute) || !/^\d{1,2}$/.test(hour)) return draft;
  draft.selectedTime = `${hour.padStart(2, "0")}:${minute.padStart(2, "0")}`;
  if (month === "*" && weekday === "*") {
    const step = /^\*\/(\d+)$/.exec(day)?.[1];
    if (day === "*") {
      draft.frequency = "daily";
    } else if (step) {
      draft.frequency = "custom";
      draft.customInterval = { unit: "days", value: step };
    } else if (/^\d{1,2}(,\d{1,2})*$/.test(day)) {
      draft.frequency = "monthly";
      draft.selectedMonthDays = day.split(",").map(Number);
    }
  } else if (day === "*" && month === "*" && /^[0-6](,[0-6])*$/.test(weekday)) {
    draft.frequency = "weekly";
    draft.selectedWeekDays = weekday.split(",").map(Number);
  } else if (
    /^0*1$/.test(day) &&
    weekday === "*" &&
    /^\d{1,2}(,\d{1,2})*$/.test(month)
  ) {
    draft.frequency = "yearly";
    draft.selectedMonths = month.split(",").map(Number);
  }
  return draft;
}

export function useCronScheduler(
  initialExpression: string | undefined,
  onChange: (expression: string) => void,
) {
  const [initial] = useState(() => initialSchedule(initialExpression));
  const [frequency, setFrequency] = useState(initial.frequency);
  const [selectedMinute, setSelectedMinute] = useState(initial.selectedMinute);
  const [selectedTime, setSelectedTime] = useState(initial.selectedTime);
  const [selectedWeekDays, setSelectedWeekDays] = useState(
    initial.selectedWeekDays,
  );
  const [selectedMonthDays, setSelectedMonthDays] = useState(
    initial.selectedMonthDays,
  );
  const [selectedMonths, setSelectedMonths] = useState(initial.selectedMonths);
  const [customInterval, setCustomInterval] = useState(initial.customInterval);

  const [hour, minute] = selectedTime.split(":").map(Number);
  const expression =
    frequency === "saved"
      ? initial.savedExpression
      : makeCronExpression({
          frequency,
          minute: frequency === "hourly" ? Number(selectedMinute) : minute,
          hour,
          days: frequency === "weekly" ? selectedWeekDays : selectedMonthDays,
          months: selectedMonths,
          customInterval: {
            ...customInterval,
            value: parseCustomInterval(customInterval.value),
          },
        });
  useEffect(() => {
    onChange(expression);
  }, [expression, onChange]);

  return {
    frequency,
    setFrequency,
    selectedMinute,
    setSelectedMinute,
    selectedTime,
    setSelectedTime,
    selectedWeekDays,
    setSelectedWeekDays,
    selectedMonthDays,
    setSelectedMonthDays,
    selectedMonths,
    setSelectedMonths,
    customInterval,
    setCustomInterval,
    savedLabel: initial.savedLabel,
  };
}
