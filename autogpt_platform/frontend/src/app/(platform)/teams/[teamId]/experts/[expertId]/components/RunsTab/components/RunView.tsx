import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { MessageResponse } from "@/components/organisms/Message/Message";

import { formatWhen } from "../../../dates";
import type { Named } from "../../../useReader";
import type { Run } from "../../../useTeamRuns";
import { RUN_MARKS, sayDuration, sayUsage } from "../helpers";
import { useRunView } from "../useRunView";
import { RunSteps } from "./RunSteps";

interface Props {
  run: Run;
  expert: TeamExpert;
  /** As a sentence says it. */
  teamName: string;
  timeZone: string;
  usage: Named | null;
}

/** One run, to read: nobody can answer it. */
export function RunView({ run, expert, teamName, timeZone, usage }: Props) {
  const view = useRunView({ run, expert });
  const mark = RUN_MARKS[run.status];
  const when = formatWhen(new Date(run.started_at), { timeZone });
  const usedBy = sayUsage(usage);

  return (
    <article aria-label={run.title} className="flex w-full flex-col gap-6">
      <div className="flex flex-col gap-1.5">
        <Text as="h2" variant="h5" className="break-words">
          {run.title}
        </Text>
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant={mark.variant} size="small">
            {mark.label}
          </Badge>
          <Text as="span" variant="small" tone="secondary">
            {[when, sayDuration(run)].filter(Boolean).join(" · ")}
          </Text>
        </div>
        {usedBy ? (
          <Text variant="small" tone="muted">
            {usedBy}
          </Text>
        ) : null}
        {run.reason ? (
          <Text
            variant="small"
            tone={run.status === "failed" ? "danger" : "secondary"}
          >
            {run.reason}
          </Text>
        ) : null}
      </div>
      {view.isLoading ? <Skeleton className="h-40 w-full rounded-xl" /> : null}
      {view.isError ? (
        <div role="alert" className="flex items-center gap-3">
          <Text variant="body" tone="muted">
            Couldn&apos;t load this run.
          </Text>
          <Button variant="secondary" size="small" onClick={view.retry}>
            Try again
          </Button>
        </div>
      ) : null}
      {view.result ? (
        <section className="flex flex-col gap-2">
          <Text as="h3" variant="body" weight="medium" tone="primary">
            Result
          </Text>
          <div className="text-body-md text-foreground-body">
            <MessageResponse>{view.result}</MessageResponse>
          </div>
        </section>
      ) : null}
      {view.isLoading || view.isError ? null : (
        <RunSteps view={view} expertName={expert.name} />
      )}
      <div className="rounded-xl bg-surface-hover px-4 py-3">
        <Text variant="small" tone="secondary">
          Everyone in {teamName} can read this run. Nobody can answer it or open
          its files.
        </Text>
      </div>
    </article>
  );
}
