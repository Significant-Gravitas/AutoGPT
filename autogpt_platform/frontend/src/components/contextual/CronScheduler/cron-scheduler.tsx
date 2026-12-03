import React, { useId } from "react";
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
  type CronFrequency,
  CUSTOM_INTERVAL_MAX,
} from "@/lib/cron-expression-utils";
import { useCronScheduler } from "@/lib/hooks/useCronScheduler";
import { useCustomIntervalField } from "@/lib/hooks/useCustomIntervalField";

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
  const intervalField = useCustomIntervalField({
    interval: customInterval,
    onChange: setCustomInterval,
  });
  const intervalErrorId = useId();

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
          onValueChange={(value: CronFrequency) => setFrequency(value)}
        >
          <SelectTrigger>
            <SelectValue placeholder="Select frequency" />
          </SelectTrigger>
          <SelectContent>
            {frequency === "saved" && (
              <SelectItem value="saved">{savedLabel}</SelectItem>
            )}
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
            <Select value={selectedMinute} onValueChange={setSelectedMinute}>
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
                aria-invalid={intervalField.error ? true : undefined}
                aria-describedby={
                  intervalField.error ? intervalErrorId : undefined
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
            {intervalField.error && (
              <Text
                id={intervalErrorId}
                variant="body"
                leading="5"
                tone="error"
              >
                {intervalField.error}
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
                  setSelectedWeekDays([]);
                } else {
                  setSelectedWeekDays(weekDays.map((day) => day.value));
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
              onClick={() => setSelectedWeekDays([1, 2, 3, 4, 5])}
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
              onClick={() => setSelectedWeekDays([0, 6])}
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
                  setSelectedWeekDays((prev) =>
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
                setSelectedMonthDays(
                  Array.from({ length: 31 }, (_, i) => i + 1),
                );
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
                setSelectedMonthDays([]);
              }}
            >
              Customize
            </Button>
            <Button
              variant="compact-outline"
              size="compact"
              onClick={() => setSelectedMonthDays([15])}
            >
              15th
            </Button>
            <Button
              variant="compact-outline"
              size="compact"
              onClick={() => setSelectedMonthDays([31])}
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
                    setSelectedMonthDays((prev) =>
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
                  setSelectedMonths([]);
                } else {
                  setSelectedMonths(
                    Array.from({ length: 12 }, (_, i) => i + 1),
                  );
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
                    setSelectedMonths((prev) =>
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
        frequency !== "saved" &&
        !(frequency === "custom" && customInterval.unit !== "days") && (
          <div className="flex items-center gap-4 space-y-2">
            <Label className="pt-2">At</Label>
            <BaseInput
              type="time"
              value={selectedTime}
              onChange={(e) => setSelectedTime(e.target.value)}
            />
          </div>
        )}
    </div>
  );
}
