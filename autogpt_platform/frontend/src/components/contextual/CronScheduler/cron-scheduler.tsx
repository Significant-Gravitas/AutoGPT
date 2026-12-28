import { getKeptScheduleNote, useSavedCron } from "@/lib/hooks/useSavedCron";
import React, { useEffect, useId, useState } from "react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/atoms/Select/components/SelectPrimitives";
import { Label } from "@/components/atoms/Label/Label";
import { BaseInput } from "@/components/atoms/Input/BaseInput";
import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";
import {
  CronFrequency,
  CUSTOM_INTERVAL_MAX,
  expandMonthDays,
  expandWeekDays,
  isDayStep,
  isEveryWeekDay,
  isCronFrequency,
  makeCronExpression,
  parseCustomInterval,
  safeHumanizeCronExpression,
} from "@/lib/cron-expression-utils";
import {
  type CustomIntervalDraft,
  useCustomIntervalField,
} from "@/lib/hooks/useCustomIntervalField";

const weekDays = [
  { label: "Su", value: 0 },
  { label: "Mo", value: 1 },
  { label: "Tu", value: 2 },
  { label: "We", value: 3 },
  { label: "Th", value: 4 },
  { label: "Fr", value: 5 },
  { label: "Sa", value: 6 },
];

const months = [
  { label: "Jan", value: "January" },
  { label: "Feb", value: "February" },
  { label: "Mar", value: "March" },
  { label: "Apr", value: "April" },
  { label: "May", value: "May" },
  { label: "Jun", value: "June" },
  { label: "Jul", value: "July" },
  { label: "Aug", value: "August" },
  { label: "Sep", value: "September" },
  { label: "Oct", value: "October" },
  { label: "Nov", value: "November" },
  { label: "Dec", value: "December" },
];

type CronSchedulerProps = {
  onCronExpressionChange: (cronExpression: string) => void;
  initialCronExpression?: string;
};

export function CronScheduler({
  onCronExpressionChange,
  initialCronExpression,
}: CronSchedulerProps): React.ReactElement {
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
  const { preservedCron, edit } = useSavedCron(initialCronExpression);
  const changeTime = edit(setSelectedTime);
  const changeWeekDays = edit(setSelectedWeekDays);
  const changeMonthDays = edit(setSelectedMonthDays);
  const changeMonths = edit(setSelectedMonths);
  const intervalField = useCustomIntervalField({
    interval: customInterval,
    onChange: edit(setCustomInterval),
  });
  const intervalErrorId = useId();
  const savedStep =
    preservedCron && intervalField.error ? preservedCron : undefined;
  const intervalError = savedStep ? undefined : intervalField.error;

  // Parse initial cron expression and set state
  useEffect(() => {
    if (!initialCronExpression) {
      // Reset to defaults when no initial expression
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

    // Reset all state first
    setSelectedWeekDays([]);
    setSelectedMonthDays([]);
    setSelectedMonths([]);

    // Parse patterns in order of specificity
    if (
      minute === "*" &&
      hour === "*" &&
      dayOfMonth === "*" &&
      month === "*" &&
      dayOfWeek === "*"
    ) {
      setFrequency("every minute");
    } else if (
      hour === "*" &&
      dayOfMonth === "*" &&
      month === "*" &&
      dayOfWeek === "*" &&
      !minute.includes("/")
    ) {
      setFrequency("hourly");
      setSelectedMinute(minute);
    } else if (
      minute.startsWith("*/") &&
      hour === "*" &&
      dayOfMonth === "*" &&
      month === "*" &&
      dayOfWeek === "*"
    ) {
      setFrequency("custom");
      const interval = parseInt(minute.substring(2));
      if (!isNaN(interval)) {
        setCustomInterval({ value: String(interval), unit: "minutes" });
      }
    } else if (
      hour.startsWith("*/") &&
      minute === "0" &&
      dayOfMonth === "*" &&
      month === "*" &&
      dayOfWeek === "*"
    ) {
      setFrequency("custom");
      const interval = parseInt(hour.substring(2));
      if (!isNaN(interval)) {
        setCustomInterval({ value: String(interval), unit: "hours" });
      }
    } else if (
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
        if (!isNaN(hourNum) && !isNaN(minuteNum)) {
          setSelectedTime(
            `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
          );
        }
      }
    } else if (dayOfMonth === "*" && month === "*" && dayOfWeek === "*") {
      setFrequency("daily");
      const hourNum = parseInt(hour);
      const minuteNum = parseInt(minute);
      if (!isNaN(hourNum) && !isNaN(minuteNum)) {
        setSelectedTime(
          `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
        );
      }
    } else if (dayOfWeek !== "*" && dayOfMonth === "*" && month === "*") {
      setFrequency("weekly");
      const hourNum = parseInt(hour);
      const minuteNum = parseInt(minute);
      if (!isNaN(hourNum) && !isNaN(minuteNum)) {
        setSelectedTime(
          `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
        );
      }
      setSelectedWeekDays(expandWeekDays(dayOfWeek) ?? []);
    } else if (dayOfMonth !== "*" && month === "*" && dayOfWeek === "*") {
      setFrequency("monthly");
      const hourNum = parseInt(hour);
      const minuteNum = parseInt(minute);
      if (!isNaN(hourNum) && !isNaN(minuteNum)) {
        setSelectedTime(
          `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
        );
      }
      // A list with a step (`*/10,5`) is shown as the days it runs on.
      const days =
        expandMonthDays(dayOfMonth) ??
        dayOfMonth
          .split(",")
          .map((d) => parseInt(d))
          .filter((d) => !isNaN(d) && d >= 1 && d <= 31);
      setSelectedMonthDays(days);
    } else if (dayOfMonth !== "*" && month !== "*" && dayOfWeek === "*") {
      setFrequency("yearly");
      const hourNum = parseInt(hour);
      const minuteNum = parseInt(minute);
      if (!isNaN(hourNum) && !isNaN(minuteNum)) {
        setSelectedTime(
          `${hourNum.toString().padStart(2, "0")}:${minuteNum.toString().padStart(2, "0")}`,
        );
      }
      const months = month
        .split(",")
        .map((m) => parseInt(m))
        .filter((m) => !isNaN(m) && m >= 1 && m <= 12);
      setSelectedMonths(months);
    }
  }, [initialCronExpression]);

  const fieldsCron = makeCronExpression({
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
  });
  // A saved schedule the fields can't show (two times a day, say) is kept
  // as it is, so say what will be saved instead of only the first time.
  // A saved uneven step is described under the interval field instead.
  const keptNote = savedStep
    ? undefined
    : getKeptScheduleNote(preservedCron, fieldsCron);

  useEffect(() => {
    onCronExpressionChange(preservedCron ?? fieldsCron);
  }, [preservedCron, fieldsCron, onCronExpressionChange]);

  return (
    <div className="max-w-md space-y-6">
      <div className="space-y-4">
        <Label>
          <Text
            variant="large"
            weight="medium"
            leading="6"
            as="span"
            tone="inherit"
          >
            Repeat
          </Text>
        </Label>

        <Select
          value={frequency}
          onValueChange={(value) => {
            if (isCronFrequency(value)) edit(setFrequency)(value);
          }}
        >
          <SelectTrigger>
            <SelectValue placeholder="Select frequency" />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="hourly">Every Hour</SelectItem>
            <SelectItem value="daily">Daily</SelectItem>
            <SelectItem value="weekly">Weekly</SelectItem>
            <SelectItem value="monthly">Monthly</SelectItem>
            <SelectItem value="yearly">Yearly</SelectItem>
            <SelectItem value="custom">Custom</SelectItem>
          </SelectContent>
        </Select>

        {frequency === "hourly" && (
          <div className="flex items-center gap-2">
            <Label>At minute</Label>
            <Select
              value={selectedMinute}
              onValueChange={edit(setSelectedMinute)}
            >
              <SelectTrigger className="w-24">
                <SelectValue placeholder="Select minute" />
              </SelectTrigger>
              <SelectContent>
                {[0, 15, 30, 45].map((min) => (
                  <SelectItem key={min} value={min.toString()}>
                    {min}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        )}

        {frequency === "custom" && (
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <Label>Every</Label>
              <BaseInput
                type="number"
                min="1"
                max={CUSTOM_INTERVAL_MAX[customInterval.unit]}
                className="w-20"
                value={customInterval.value}
                onChange={intervalField.handleValueChange}
                onBlur={intervalField.handleBlur}
                aria-invalid={intervalError ? true : undefined}
                aria-describedby={
                  intervalError || savedStep ? intervalErrorId : undefined
                }
              />
              <Select
                value={customInterval.unit}
                onValueChange={intervalField.handleUnitChange}
              >
                <SelectTrigger className="w-32">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="minutes">Minutes</SelectItem>
                  <SelectItem value="hours">Hours</SelectItem>
                  <SelectItem value="days">Days</SelectItem>
                </SelectContent>
              </Select>
            </div>
            {(intervalError || savedStep) && (
              <Text
                id={intervalErrorId}
                variant="body"
                leading="5"
                tone={intervalError ? "error" : "muted"}
              >
                {savedStep
                  ? safeHumanizeCronExpression(savedStep)
                  : intervalError}
              </Text>
            )}
          </div>
        )}
      </div>

      {frequency === "weekly" && (
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <Label>On</Label>
            <Button
              variant="compact-outline"
              size="compact-sm"
              onClick={() => {
                if (selectedWeekDays.length === weekDays.length) {
                  changeWeekDays([]);
                } else {
                  changeWeekDays(weekDays.map((day) => day.value));
                }
              }}
            >
              <Text
                variant="small"
                weight="medium"
                leading="4"
                as="span"
                tone="inherit"
              >
                {selectedWeekDays.length === weekDays.length
                  ? "Deselect All"
                  : "Select All"}
              </Text>
            </Button>
            <Button
              variant="compact-outline"
              size="compact-sm"
              onClick={() => changeWeekDays([1, 2, 3, 4, 5])}
            >
              <Text
                variant="small"
                weight="medium"
                leading="4"
                as="span"
                tone="inherit"
              >
                Weekdays
              </Text>
            </Button>
            <Button
              variant="compact-outline"
              size="compact-sm"
              onClick={() => changeWeekDays([0, 6])}
            >
              <Text
                variant="small"
                weight="medium"
                leading="4"
                as="span"
                tone="inherit"
              >
                Weekends
              </Text>
            </Button>
          </div>
          <div className="flex flex-wrap gap-2">
            {weekDays.map((day) => (
              <Button
                key={day.value}
                variant={
                  selectedWeekDays.includes(day.value)
                    ? "compact-primary"
                    : "compact-outline"
                }
                size="compact-icon"
                className="h-10 w-10"
                onClick={() => {
                  changeWeekDays((prev) =>
                    prev.includes(day.value)
                      ? prev.filter((d) => d !== day.value)
                      : [...prev, day.value],
                  );
                }}
              >
                {day.label}
              </Button>
            ))}
          </div>
          {selectedWeekDays.length === 0 && (
            <Text variant="body" leading="5" tone="error">
              Please select at least one day of the week
            </Text>
          )}
        </div>
      )}
      {frequency === "monthly" && (
        <div className="space-y-4">
          <Label>Days of Month</Label>
          <div className="flex gap-2">
            <Button
              variant={
                selectedMonthDays.length === 31
                  ? "compact-primary"
                  : "compact-outline"
              }
              size="compact"
              onClick={() => {
                changeMonthDays(Array.from({ length: 31 }, (_, i) => i + 1));
              }}
            >
              All Days
            </Button>
            <Button
              variant={
                selectedMonthDays.length < 31 && selectedMonthDays.length > 0
                  ? "compact-primary"
                  : "compact-outline"
              }
              size="compact"
              onClick={() => {
                changeMonthDays([]);
              }}
            >
              Customize
            </Button>
            <Button
              variant="compact-outline"
              size="compact"
              onClick={() => changeMonthDays([15])}
            >
              15th
            </Button>
            <Button
              variant="compact-outline"
              size="compact"
              onClick={() => changeMonthDays([31])}
            >
              Last Day
            </Button>
          </div>
          {selectedMonthDays.length < 31 && (
            <div className="flex flex-wrap gap-2">
              {Array.from({ length: 31 }, (_, i) => (
                <Button
                  key={i + 1}
                  variant={
                    selectedMonthDays.includes(i + 1)
                      ? "compact-primary"
                      : "compact-outline"
                  }
                  size="compact-icon"
                  className="h-10 w-10"
                  onClick={() => {
                    changeMonthDays((prev) =>
                      prev.includes(i + 1)
                        ? prev.filter((d) => d !== i + 1)
                        : [...prev, i + 1],
                    );
                  }}
                >
                  {i + 1}
                </Button>
              ))}
            </div>
          )}
          {selectedMonthDays.length === 0 && (
            <Text variant="body" leading="5" tone="error">
              Please select at least one day of the month
            </Text>
          )}
        </div>
      )}
      {frequency === "yearly" && (
        <div className="space-y-4">
          <Label>Months</Label>
          <div className="flex gap-2">
            <Button
              variant="compact-outline"
              size="compact-sm"
              onClick={() => {
                if (selectedMonths.length === months.length) {
                  changeMonths([]);
                } else {
                  changeMonths(Array.from({ length: 12 }, (_, i) => i + 1));
                }
              }}
            >
              <Text
                variant="small"
                weight="medium"
                leading="4"
                as="span"
                tone="inherit"
              >
                {selectedMonths.length === months.length
                  ? "Deselect All"
                  : "Select All"}
              </Text>
            </Button>
          </div>
          <div className="flex flex-wrap gap-2">
            {months.map((month, i) => {
              const monthNumber = i + 1;
              return (
                <Button
                  key={i}
                  variant={
                    selectedMonths.includes(monthNumber)
                      ? "compact-primary"
                      : "compact-outline"
                  }
                  size="compact"
                  className="px-2"
                  onClick={() => {
                    changeMonths((prev) =>
                      prev.includes(monthNumber)
                        ? prev.filter((m) => m !== monthNumber)
                        : [...prev, monthNumber],
                    );
                  }}
                >
                  {month.label}
                </Button>
              );
            })}
          </div>
          {selectedMonths.length === 0 && (
            <Text variant="body" leading="5" tone="error">
              Please select at least one month
            </Text>
          )}
        </div>
      )}

      {frequency !== "hourly" &&
        !(frequency === "custom" && customInterval.unit !== "days") && (
          <div className="flex items-center gap-4 space-y-2">
            <Label className="pt-2">At</Label>
            <BaseInput
              type="time"
              value={selectedTime}
              onChange={(e) => changeTime(e.target.value)}
            />
          </div>
        )}

      {keptNote && (
        <Text variant="body" leading="5" tone="muted">
          {keptNote}
        </Text>
      )}
    </div>
  );
}
