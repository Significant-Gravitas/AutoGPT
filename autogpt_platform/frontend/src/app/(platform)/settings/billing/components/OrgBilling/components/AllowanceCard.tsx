import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { useAutopilotUsageCard } from "../../SubscriptionTab/AutopilotUsageCard/useAutopilotUsageCard";
import { AllowanceBar } from "./AllowanceBar";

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
