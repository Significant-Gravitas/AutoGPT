"use client";

import { useId } from "react";

import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

interface Props {
  label: string;
  description: string;
  checked: boolean;
  /** It doesn't apply just now, so the whole row is dimmed. */
  disabled?: boolean;
  /** Somebody else's to change: only the switch is dimmed. */
  readOnly?: boolean;
  describedBy?: string;
  onCheckedChange: () => void;
}

export function SettingRow({
  label,
  description,
  checked,
  disabled,
  readOnly,
  describedBy,
  onCheckedChange,
}: Props) {
  const switchId = useId();
  const descriptionId = useId();
  const isLocked = disabled || readOnly;

  return (
    <div
      data-slot="setting-row"
      className="flex items-center justify-between gap-4"
    >
      <div className={cn("flex flex-col", disabled && "opacity-50")}>
        <label
          htmlFor={switchId}
          className={isLocked ? "cursor-not-allowed" : "cursor-pointer"}
        >
          <Text variant="body" weight="medium" as="span">
            {label}
          </Text>
        </label>
        <Text id={descriptionId} variant="small" as="span" tone="muted">
          {description}
        </Text>
      </div>
      <Switch
        id={switchId}
        checked={checked}
        disabled={isLocked}
        onCheckedChange={onCheckedChange}
        aria-describedby={[descriptionId, describedBy]
          .filter(Boolean)
          .join(" ")}
      />
    </div>
  );
}
