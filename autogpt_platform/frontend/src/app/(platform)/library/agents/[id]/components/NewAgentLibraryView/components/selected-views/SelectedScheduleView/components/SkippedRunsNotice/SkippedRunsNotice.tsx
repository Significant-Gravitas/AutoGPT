import type { SkippedRunsView } from "@/app/api/__generated__/models/skippedRunsView";
import { Text } from "@/components/atoms/Text/Text";
import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";
import { formatInTimezone, getTimezoneDisplayName } from "@/lib/timezone-utils";
import { skippedRunsCopy } from "./helpers";

interface Props {
  skippedRuns: SkippedRunsView;
  timezone: string;
  forExpert: boolean;
}

export function SkippedRunsNotice({ skippedRuns, timezone, forExpert }: Props) {
  const { reason, fix } = skippedRunsCopy({
    problem: skippedRuns.problem,
    forExpert,
    endedShare: skippedRuns.ended_share,
  });
  const since = formatInTimezone(skippedRuns.since, timezone, {
    year: "numeric",
    month: "long",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });

  return (
    <Alert variant="warning">
      <AlertTitle>This schedule is skipping its runs</AlertTitle>
      <AlertDescription>
        <div className="flex flex-col gap-1">
          <Text variant="body">
            {reason} {fix}
          </Text>
          <Text variant="small" tone="secondary">
            Skipping since {since} • {getTimezoneDisplayName(timezone)}
          </Text>
        </div>
      </AlertDescription>
    </Alert>
  );
}
