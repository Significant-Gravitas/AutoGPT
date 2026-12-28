"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  makeCronExpression,
  expandMonthDays,
  expandWeekDays,
  isDayStep,
  isEveryWeekDay,
  parseCustomInterval,
} from "@/lib/cron-expression-utils";
import { type CustomIntervalDraft } from "@/lib/hooks/useCustomIntervalField";
import { getKeptScheduleNote, useSavedCron } from "@/lib/hooks/useSavedCron";
import { Text } from "@/components/atoms/Text/Text";
import { FrequencySelect } from "./FrequencySelect";
import { WeeklyPicker } from "./WeeklyPicker";
import { MonthlyPicker } from "./MonthlyPicker";
import { YearlyPicker } from "./YearlyPicker";
import { CustomInterval } from "./CustomInterval";
import { TimeAt } from "./TimeAt";

export type CronFrequency =
  | "hourly"
  | "daily"
  | "weekly"
  | "monthly"
  | "yearly"
  | "custom"
  | "every minute";

type Props = {
  onCronExpressionChange: (cron: string) => void;
  initialCronExpression?: string;
};

export function CronScheduler({
  onCronExpressionChange,
  initialCronExpression: initialValue,
}: Props) {
  // The modal echoes the draft back as a prop. Only the original value
  // can be preserved, including while the fields are being initialized.
  const [initialCronExpression] = useState(initialValue);
  const [frequency, setFrequency] = useState<CronFrequency>("daily");
  const [selectedMinute, setSelectedMinute] = useState<string>("0");
  const [selectedTime, setSelectedTime] = useState<string>("09:00");
  const [selectedWeekDays, setSelectedWeekDays] = useState<number[]>([]);
  const [selectedMonthDays, setSelectedMonthDays] = useState<number[]>([]);
  const [selectedMonths, setSelectedMonths] = useState<number[]>([]);
  const [customInterval, setCustomInterval] = useState<CustomIntervalDraft>({
    value: "1",
    unit: "minutes",
  });

  // A recommendation is sent untouched only when it can be described exactly,
  // so the note below says what will run; otherwise what the fields show is
  // sent (`* 9 * * 1-5` would otherwise run every minute from 9:00 to 9:59).
  const { preservedCron, edit } = useSavedCron(initialCronExpression, {
    onlyWhenDescribed: true,
  });

  // Stays false until the effect below has read the initial expression into
  // the fields, so the default fields (Daily at 09:00) are never reported to
  // the modal or compared against the kept schedule in the meantime.
  const [initialized, setInitialized] = useState(false);

  useEffect(() => {
    setInitialized(true);

    if (!initialCronExpression) {
      setFrequency("daily");
      setSelectedWeekDays([]);
      setSelectedMonthDays([]);
      setSelectedMonths([]);
      return;
    }

    const parts = initialCronExpression.trim().split(/\s+/);
    if (parts.length !== 5) return;

    const [minute, hour, dayOfMonth, month, listedWeekDays] = parts;
    // A day-of-week field naming all seven days (`0-6`, `1-7`) is every day.
    const dayOfWeek =
      dayOfMonth === "*" && isEveryWeekDay(listedWeekDays)
        ? "*"
        : listedWeekDays;
    setSelectedWeekDays([]);
    setSelectedMonthDays([]);
    setSelectedMonths([]);

    if (
      minute === "*" &&
      hour === "*" &&
      dayOfMonth === "*" &&
      month === "*" &&
      dayOfWeek === "*"
    ) {
      setFrequency("every minute");
      return;
    }

    if (
      hour === "*" &&
      dayOfMonth === "*" &&
      month === "*" &&
      dayOfWeek === "*" &&
      !minute.includes("/")
    ) {
      setFrequency("hourly");
      setSelectedMinute(minute);
      return;
    }

    if (
      minute.startsWith("*/") &&
      hour === "*" &&
      dayOfMonth === "*" &&
      month === "*" &&
      dayOfWeek === "*"
    ) {
      setFrequency("custom");
      const interval = parseInt(minute.substring(2));
      if (!isNaN(interval))
        setCustomInterval({ value: String(interval), unit: "minutes" });
      return;
    }

    if (
      hour.startsWith("*/") &&
      minute === "0" &&
      dayOfMonth === "*" &&
      month === "*" &&
      dayOfWeek === "*"
    ) {
      setFrequency("custom");
      const interval = parseInt(hour.substring(2));
      if (!isNaN(interval))
        setCustomInterval({ value: String(interval), unit: "hours" });
      return;
    }

    if (
      isDayStep(dayOfMonth) &&
      month === "*" &&
      dayOfWeek === "*" &&
      !minute.includes("/") &&
      !hour.includes("/")
    ) {
      setFrequency("custom");
      const interval = parseInt(dayOfMonth.substring(2));
      if (!isNaN(interval)) {
        setCustomInterval({ value: String(interval), unit: "days" });
        const hourNum = parseInt(hour);
        const minuteNum = parseInt(minute);
        if (!isNaN(hourNum) && !isNaN(minuteNum))
          setSelectedTime(
            `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
          );
      }
      return;
    }

    if (dayOfMonth === "*" && month === "*" && dayOfWeek === "*") {
      setFrequency("daily");
      const hourNum = parseInt(hour);
      const minuteNum = parseInt(minute);
      if (!isNaN(hourNum) && !isNaN(minuteNum))
        setSelectedTime(
          `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
        );
      return;
    }

    if (dayOfWeek !== "*" && dayOfMonth === "*" && month === "*") {
      setFrequency("weekly");
      const hourNum = parseInt(hour);
      const minuteNum = parseInt(minute);
      if (!isNaN(hourNum) && !isNaN(minuteNum))
        setSelectedTime(
          `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
        );
      setSelectedWeekDays(expandWeekDays(dayOfWeek) ?? []);
      return;
    }

    if (dayOfMonth !== "*" && month === "*" && dayOfWeek === "*") {
      setFrequency("monthly");
      const hourNum = parseInt(hour);
      const minuteNum = parseInt(minute);
      if (!isNaN(hourNum) && !isNaN(minuteNum))
        setSelectedTime(
          `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
        );
      // A list with a step (`*/10,5`) is shown as the days it runs on.
      const days =
        expandMonthDays(dayOfMonth) ??
        dayOfMonth
          .split(",")
          .map((d) => parseInt(d))
          .filter((d) => !isNaN(d) && d >= 1 && d <= 31);
      setSelectedMonthDays(days);
      return;
    }

    if (dayOfMonth !== "*" && month !== "*" && dayOfWeek === "*") {
      setFrequency("yearly");
      const hourNum = parseInt(hour);
      const minuteNum = parseInt(minute);
      if (!isNaN(hourNum) && !isNaN(minuteNum))
        setSelectedTime(
          `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
        );
      const months = month
        .split(",")
        .map((m) => parseInt(m))
        .filter((m) => !isNaN(m) && m >= 1 && m <= 12);
      setSelectedMonths(months);
    }
  }, [initialCronExpression]);

  const cronExpression = useMemo(
    () =>
      makeCronExpression({
        frequency,
        minute:
          frequency === "hourly"
            ? parseInt(selectedMinute)
            : parseInt(selectedTime.split(":")[1]),
        hour: parseInt(selectedTime.split(":")[0]),
        days:
          frequency === "weekly"
            ? selectedWeekDays
            : frequency === "monthly"
              ? selectedMonthDays
              : [],
        months: frequency === "yearly" ? selectedMonths : [],
        customInterval:
          frequency === "custom"
            ? {
                unit: customInterval.unit,
                value: parseCustomInterval(customInterval.value),
              }
            : { unit: "minutes", value: 1 },
      }),
    [
      frequency,
      selectedMinute,
      selectedTime,
      selectedWeekDays,
      selectedMonthDays,
      selectedMonths,
      customInterval,
    ],
  );

  useEffect(() => {
    if (initialized) onCronExpressionChange(preservedCron ?? cronExpression);
  }, [initialized, preservedCron, cronExpression, onCronExpressionChange]);

  const keptNote = initialized
    ? getKeptScheduleNote(
        preservedCron,
        cronExpression,
        "Uses the suggested schedule",
      )
    : undefined;

  return (
    <div>
      <FrequencySelect
        value={frequency}
        onChange={edit(setFrequency)}
        selectedMinute={selectedMinute}
        onMinuteChange={edit(setSelectedMinute)}
      />

      {frequency === "custom" && (
        <CustomInterval
          preserveSavedTiming={!!preservedCron}
          value={customInterval}
          onChange={edit(setCustomInterval)}
        />
      )}

      {frequency === "weekly" && (
        <WeeklyPicker
          values={selectedWeekDays}
          onChange={edit(setSelectedWeekDays)}
        />
      )}

      {frequency === "monthly" && (
        <MonthlyPicker
          values={selectedMonthDays}
          onChange={edit(setSelectedMonthDays)}
        />
      )}

      {frequency === "yearly" && (
        <YearlyPicker
          values={selectedMonths}
          onChange={edit(setSelectedMonths)}
        />
      )}

      {frequency !== "hourly" &&
        !(frequency === "custom" && customInterval.unit !== "days") && (
          <TimeAt
            value={selectedTime}
            onChange={edit(setSelectedTime)}
            label={
              frequency === "custom" && customInterval.unit === "days"
                ? "Starting at"
                : "At"
            }
          />
        )}

      {keptNote && (
        <Text variant="body" tone="muted">
          {keptNote}
        </Text>
      )}
    </div>
  );
}
