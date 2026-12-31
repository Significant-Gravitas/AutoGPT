import type { CSSProperties } from "react";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { formatUsagePercent } from "@/services/usageExperience/helpers";

import { formatRelativeReset } from "../../../helpers";
import {
  useAutopilotUsageCard,
  type UsageWindowView,
} from "../../SubscriptionTab/AutopilotUsageCard/useAutopilotUsageCard";

export function AllowanceCard() {
  const { today, week, status, unlimited, isLoading, isError, retry } =
    useAutopilotUsageCard();

  if (isLoading) return <Skeleton className="h-44 w-full rounded-2xl" />;
  if (isError || (!today && !week && !unlimited))
    return <ErrorCard context="your allowance" onRetry={() => void retry()} />;

  return (
    <section
      aria-label="Your allowance"
      className="flex flex-col gap-4 rounded-2xl border border-border-base bg-surface p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <Text variant="large" weight="medium" as="h2">
          Your allowance
        </Text>
        {unlimited ? null : (
          <Text variant="small" tone={status.tone}>
            {status.label}
          </Text>
        )}
      </div>
      {unlimited ? (
        <Text variant="body">No usage limit</Text>
      ) : (
        <>
          <div className="grid gap-x-8 gap-y-4 sm:grid-cols-2">
            {today ? <AllowanceBar window={today} /> : null}
            {week ? <AllowanceBar window={week} /> : null}
          </div>
          <Text variant="small" tone="secondary">
            For your chats, and yours alone. Hitting the limit never adds a
            charge.
          </Text>
        </>
      )}
    </section>
  );
}

function AllowanceBar({ window }: { window: UsageWindowView }) {
  const percent = Math.min(Math.max(window.percent, 0), 100);
  const reset = formatRelativeReset(window.resetsAt, { withTimeZone: false });
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between gap-3">
        <Text variant="body" weight="medium">
          {window.label}
        </Text>
        <Text variant="small" tone="secondary" tabular>
          {formatUsagePercent(percent)} used · {reset.prefix} {reset.value}
        </Text>
      </div>
      <div
        role="progressbar"
        aria-label={`${window.label} usage`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={percent}
        className="h-2 overflow-hidden rounded-pill bg-surface-hover"
      >
        <div
          className={`h-full w-[var(--usage-percent)] rounded-pill transition-[width] duration-300 motion-reduce:transition-none ${percent >= 100 ? "bg-orange" : "bg-brand"}`}
          style={{ "--usage-percent": `${percent}%` } as CSSProperties}
        />
      </div>
    </div>
  );
}
