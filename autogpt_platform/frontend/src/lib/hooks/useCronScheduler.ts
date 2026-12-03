import { useEffect, useState } from "react";
import {
  makeCronExpression,
  parseCustomInterval,
} from "@/lib/cron-expression-utils";
import { parseCronSchedule } from "@/lib/parse-cron-schedule";

export function useCronScheduler(
  initialExpression: string | undefined,
  onChange: (expression: string) => void,
) {
  const [initial] = useState(() => parseCronSchedule(initialExpression));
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
