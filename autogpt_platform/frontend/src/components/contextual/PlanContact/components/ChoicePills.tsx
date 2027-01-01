import { Tick02Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

interface Props<T extends string> {
  label: string;
  name: string;
  options: { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
  /** After the last pill, in its row. */
  children?: ReactNode;
}

export function ChoicePills<T extends string>({
  label,
  name,
  options,
  value,
  onChange,
  children,
}: Props<T>) {
  return (
    <fieldset className="flex min-w-0 flex-col gap-2">
      <Text variant="small" tone="muted" as="span" aria-hidden>
        {label}
      </Text>
      <legend className="sr-only">{label}</legend>
      <div className="flex flex-wrap gap-2">
        {options.map((option) => (
          <label
            key={option.value}
            className="inline-flex min-h-9 max-w-full cursor-pointer items-center gap-1.5 rounded-pill border border-border-base bg-surface px-3.5 py-1.5 text-body leading-5 text-foreground-body transition-colors hover:bg-surface-muted has-[:checked]:border-action has-[:checked]:bg-action has-[:checked]:font-medium has-[:checked]:text-action-foreground has-[:checked]:hover:bg-action has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-focus has-[:focus-visible]:ring-offset-2"
          >
            <input
              type="radio"
              name={name}
              value={option.value}
              checked={option.value === value}
              onChange={() => onChange(option.value)}
              className="sr-only"
            />
            {option.value === value ? (
              <Icon icon={Tick02Icon} size={14} className="shrink-0" />
            ) : null}
            <span className="min-w-0 break-words">{option.label}</span>
          </label>
        ))}
        {children}
      </div>
    </fieldset>
  );
}
