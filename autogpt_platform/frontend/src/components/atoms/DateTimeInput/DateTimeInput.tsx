"use client";

import * as React from "react";
import { Calendar03Icon, Clock01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";

import { Text } from "../Text/Text";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { Calendar } from "@/components/atoms/Calendar/Calendar";

function toLocalISODateTimeString(d: Date) {
  const year = d.getFullYear();
  const month = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  const hours = String(d.getHours()).padStart(2, "0");
  const minutes = String(d.getMinutes()).padStart(2, "0");
  return `${year}-${month}-${day}T${hours}:${minutes}`;
}

function parseISODateTimeString(s?: string): Date | undefined {
  if (!s) return undefined;
  // Expecting "YYYY-MM-DDTHH:MM" or "YYYY-MM-DD HH:MM"
  const normalized = s.replace(" ", "T");
  const date = new Date(normalized);
  return isNaN(date.getTime()) ? undefined : date;
}

export interface DateTimeInputProps {
  value?: string;
  onChange?: (value?: string) => void;
  /** The calendar opened or closed: until it closes, the time isn't final. */
  onOpenChange?: (isOpen: boolean) => void;
  disabled?: boolean;
  readonly?: boolean;
  placeholder?: string;
  autoFocus?: boolean;
  className?: string;
  label?: string;
  hideLabel?: boolean;
  error?: string;
  hint?: React.ReactNode;
  id?: string;
  size?: "default" | "small";
  wrapperClassName?: string;
  "aria-label"?: string;
  "aria-labelledby"?: string;
  "aria-describedby"?: string;
}

export const DateTimeInput = ({
  value,
  onChange,
  onOpenChange,
  disabled = false,
  readonly = false,
  placeholder,
  autoFocus,
  className,
  label,
  hideLabel = false,
  error,
  hint,
  id,
  size = "default",
  wrapperClassName,
  "aria-label": ariaLabel,
  "aria-labelledby": ariaLabelledBy,
  "aria-describedby": ariaDescribedBy,
}: DateTimeInputProps) => {
  const selected = React.useMemo(() => parseISODateTimeString(value), [value]);
  const [isOpen, setIsOpen] = React.useState(false);
  const handleOpenChange = (willBeOpen: boolean) => {
    setIsOpen(willBeOpen);
    onOpenChange?.(willBeOpen);
  };
  const [timeValue, setTimeValue] = React.useState("");
  const timeInputId = React.useId();
  const errorId = React.useId();

  // Update time value when selected date changes
  React.useEffect(() => {
    if (selected) {
      const hours = String(selected.getHours()).padStart(2, "0");
      const minutes = String(selected.getMinutes()).padStart(2, "0");
      setTimeValue(`${hours}:${minutes}`);
    } else {
      setTimeValue("");
    }
  }, [selected]);

  const setDate = (d?: Date) => {
    if (!d) {
      onChange?.(undefined);
      handleOpenChange(false);
      return;
    }

    // If we have a time value, apply it to the selected date
    if (timeValue) {
      const [hours, minutes] = timeValue.split(":").map(Number);
      if (!isNaN(hours) && !isNaN(minutes)) {
        d.setHours(hours, minutes, 0, 0);
      }
    }

    onChange?.(toLocalISODateTimeString(d));
    handleOpenChange(false);
  };

  const handleTimeChange = (time: string) => {
    setTimeValue(time);

    if (selected && time) {
      const [hours, minutes] = time.split(":").map(Number);
      if (!isNaN(hours) && !isNaN(minutes)) {
        const newDate = new Date(selected);
        newDate.setHours(hours, minutes, 0, 0);
        onChange?.(toLocalISODateTimeString(newDate));
      }
    }
  };

  const buttonText = selected
    ? selected.toLocaleDateString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric",
      }) +
      " " +
      selected.toLocaleTimeString(undefined, {
        hour: "numeric",
        minute: "2-digit",
      })
    : placeholder || "Pick date and time";

  const isDisabled = disabled || readonly;

  const triggerStyles = cn(
    // The box a ghost Button drew before this became a plain button.
    // oxlint-disable-next-line design-system/no-misused-role -- disabled text is surface-active (#DADADC); foreground-disabled is #C5C5C9, so the swap waits for a design call
    "inline-flex h-[2.875rem] min-w-[7.7rem] items-center gap-2 py-2.5 font-sans whitespace-nowrap transition-colors hover:border-surface-muted hover:bg-surface-muted focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none disabled:pointer-events-none disabled:text-surface-active",
    // Base styles matching other form components
    "rounded-3xl border border-border-base bg-surface px-4 shadow-none",
    "font-normal text-foreground-base w-full text-body leading-5",
    "placeholder:font-normal",
    // Focus and hover states
    "focus:border-foreground-subtle focus:shadow-none focus:outline-none focus:ring-1 focus:ring-foreground-subtle focus:ring-offset-0",
    // Error state
    error && "border-error focus:border-error focus:ring-error",
    // Placeholder styling
    !selected && "text-foreground-subtle",
    "justify-start text-left",
    // Size variants
    size === "default" && "h-[2.875rem] py-2.5",
    size === "small" && [
      "min-h-9", // 36px minimum
      "py-2",
      "text-body",
      "placeholder:text-body",
    ],
    className,
  );

  const timeInputStyles = cn(
    // Base styles
    "rounded-3xl border border-border-base bg-surface px-4 shadow-none",
    "font-normal text-foreground-base w-full",
    "placeholder:font-normal placeholder:text-placeholder",
    // Focus and hover states
    "focus:border-foreground-subtle focus:shadow-none focus:outline-none focus:ring-1 focus:ring-foreground-subtle focus:ring-offset-0",
    // Size variants
    size === "small" && [
      "h-9", // 36px
      "py-2",
      "text-body", // 14px font, 22px line height
      "placeholder:text-body",
    ],
    size === "default" && [
      "h-[2.875rem]", // 46px
      "py-2.5",
    ],
  );

  const inputWithError = (
    <div
      data-slot="date-time-input-field"
      className={cn("relative", error ? "mb-6" : "", wrapperClassName)}
    >
      <Popover open={isOpen} onOpenChange={handleOpenChange}>
        <PopoverTrigger asChild>
          <button
            data-slot="date-time-input-trigger"
            type="button"
            className={triggerStyles}
            disabled={isDisabled}
            autoFocus={autoFocus}
            id={id}
            aria-label={ariaLabel ?? (hideLabel && label ? label : undefined)}
            aria-labelledby={ariaLabelledBy}
            aria-invalid={error ? true : undefined}
            aria-describedby={
              [ariaDescribedBy, error && errorId].filter(Boolean).join(" ") ||
              undefined
            }
          >
            <Icon
              aria-hidden
              icon={Calendar03Icon}
              data-slot="date-time-input-date-icon"
              className={cn("mr-2", size === "default" ? "h-4 w-4" : "h-3 w-3")}
            />
            <Icon
              aria-hidden
              icon={Clock01Icon}
              data-slot="date-time-input-time-icon"
              className={cn("mr-2", size === "default" ? "h-4 w-4" : "h-3 w-3")}
            />
            {buttonText}
          </button>
        </PopoverTrigger>
        <PopoverContent
          data-slot="date-time-input-popup"
          className="w-auto rounded-medium border-border-base p-0 text-foreground-base"
          sideOffset={6}
        >
          <div data-slot="date-time-input-popup-body" className="p-3">
            <Calendar
              data-slot="date-time-input-calendar"
              mode="single"
              selected={selected}
              defaultMonth={selected}
              onSelect={setDate}
              showOutsideDays
              modifiersClassNames={{
                disabled: "pointer-events-none opacity-50",
              }}
            />
            <div
              data-slot="date-time-input-time"
              className="mt-3 border-t pt-3"
            >
              <label
                data-slot="date-time-input-time-label"
                htmlFor={timeInputId}
                className="mb-2 block text-body leading-5 font-medium text-foreground-body"
              >
                Time
              </label>
              <input
                data-slot="date-time-input-time-control"
                id={timeInputId}
                type="time"
                value={timeValue}
                onChange={(e) => handleTimeChange(e.target.value)}
                className={timeInputStyles}
                disabled={isDisabled}
                placeholder="HH:MM"
              />
            </div>
          </div>
        </PopoverContent>
      </Popover>
      {error && (
        <span
          id={errorId}
          className={cn(
            "absolute top-full left-0 mt-1 transition-opacity duration-200",
            error ? "opacity-100" : "opacity-0",
          )}
        >
          <Text
            data-slot="date-time-input-error"
            variant="small"
            weight="medium"
            as="span"
            tone="error"
            className="block"
          >
            {error || " "}
          </Text>
        </span>
      )}
    </div>
  );

  return hideLabel || !label ? (
    inputWithError
  ) : (
    <label
      data-slot="date-time-input"
      htmlFor={id}
      className="flex flex-col gap-2"
    >
      <div
        data-slot="date-time-input-header"
        className="flex items-center justify-between"
      >
        <Text
          data-slot="date-time-input-label"
          variant="body"
          weight="medium"
          as="span"
        >
          {label}
        </Text>
        {hint ? (
          <Text
            data-slot="date-time-input-hint"
            variant="small"
            as="span"
            tone="subtle"
          >
            {hint}
          </Text>
        ) : null}
      </div>
      {inputWithError}
    </label>
  );
};
