import type { CSSProperties } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { formatUsagePercent } from "@/services/usageExperience/helpers";

import { formatRelativeReset } from "../../../helpers";
import type { UsageWindowView } from "../../SubscriptionTab/AutopilotUsageCard/useAutopilotUsageCard";

interface Props {
  window: UsageWindowView;
}

// Spans, so that it can sit in a card that is a button.
export function AllowanceBar({ window }: Props) {
  const percent = Math.min(Math.max(window.percent, 0), 100);
  const reset = formatRelativeReset(window.resetsAt, { withTimeZone: false });
  return (
    <span className="flex flex-col gap-2">
      <span className="flex items-baseline justify-between gap-3">
        <Text variant="body" weight="medium" as="span">
          {window.label}
        </Text>
        <Text variant="small" tone="secondary" as="span" tabular>
          {formatUsagePercent(percent)} used · {reset.prefix} {reset.value}
        </Text>
      </span>
      <span
        role="progressbar"
        aria-label={`${window.label} usage`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        className="block h-2 overflow-hidden rounded-pill bg-surface-hover"
      >
        <span
          className={`block h-full w-[var(--usage-percent)] rounded-pill transition-[width] duration-300 motion-reduce:transition-none ${percent >= 100 ? "bg-orange" : "bg-brand"}`}
          style={{ "--usage-percent": `${percent}%` } as CSSProperties}
        />
      </span>
    </span>
  );
}
