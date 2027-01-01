import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

import { formatWhen } from "@/services/experts/reader-dates";
import { describeRun } from "../helpers";
import type { RunsTabState } from "../useRunsTab";

/** When the run that the address names can't be shown. Never another run
 *  instead. */
export function RunNotice({ tab }: { tab: RunsTabState }) {
  const { sought, timeZone } = tab;
  if (sought === null) return null;
  if (sought === "looking") {
    return <Skeleton className="h-60 w-full rounded-2xl" />;
  }
  if (typeof sought === "object") {
    return (
      <div className="flex flex-col gap-1">
        <Text as="h2" variant="h5" className="break-words">
          {sought.title}
        </Text>
        <Text variant="small" tone="secondary">
          {formatWhen(new Date(sought.started_at), { timeZone })}
        </Text>
        <Text variant="small" tone="secondary">
          {describeRun(sought)}
        </Text>
      </div>
    );
  }
  const words = {
    gone: "This run isn't here any more.",
    failed: "Couldn't load this run.",
  }[sought];
  return (
    <div role="status" className="flex flex-wrap items-center gap-3">
      <Text variant="body" tone="muted">
        {words}
      </Text>
      {sought === "failed" ? (
        <Button variant="secondary" size="small" onClick={tab.retryRun}>
          Try again
        </Button>
      ) : null}
    </div>
  );
}
