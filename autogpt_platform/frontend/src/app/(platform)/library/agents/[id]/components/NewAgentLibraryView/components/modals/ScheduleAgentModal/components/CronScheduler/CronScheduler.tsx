"use client";

import React from "react";
import { useCronScheduler } from "@/lib/hooks/useCronScheduler";
import { FrequencySelect } from "./FrequencySelect";
import { WeeklyPicker } from "./WeeklyPicker";
import { MonthlyPicker } from "./MonthlyPicker";
import { YearlyPicker } from "./YearlyPicker";
import { CustomInterval } from "./CustomInterval";
import { TimeAt } from "./TimeAt";

type Props = {
  onCronExpressionChange: (cron: string) => void;
  initialCronExpression?: string;
};

export function CronScheduler({
  onCronExpressionChange,
  initialCronExpression,
}: Props) {
  const {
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
    savedLabel,
  } = useCronScheduler(initialCronExpression, onCronExpressionChange);

  return (
    <div>
      <FrequencySelect
        value={frequency}
        onChange={setFrequency}
        selectedMinute={selectedMinute}
        savedLabel={savedLabel}
        onMinuteChange={setSelectedMinute}
      />

      {frequency === "custom" && (
        <CustomInterval value={customInterval} onChange={setCustomInterval} />
      )}

      {frequency === "weekly" && (
        <WeeklyPicker
          values={selectedWeekDays}
          onChange={setSelectedWeekDays}
        />
      )}

      {frequency === "monthly" && (
        <MonthlyPicker
          values={selectedMonthDays}
          onChange={setSelectedMonthDays}
        />
      )}

      {frequency === "yearly" && (
        <YearlyPicker values={selectedMonths} onChange={setSelectedMonths} />
      )}

      {frequency !== "hourly" &&
        frequency !== "saved" &&
        !(frequency === "custom" && customInterval.unit !== "days") && (
          <TimeAt
            value={selectedTime}
            onChange={setSelectedTime}
            label={
              frequency === "custom" && customInterval.unit === "days"
                ? "Starting at"
                : "At"
            }
          />
        )}
    </div>
  );
}
