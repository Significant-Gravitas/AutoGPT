import { PlayIcon } from "@hugeicons/core-free-icons";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { OverviewCard } from "@/app/(platform)/experts/[expertId]/components/ExpertOverview/components/OverviewCard";
import { StatTile } from "@/app/(platform)/experts/[expertId]/components/ExpertOverview/components/StatTile";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { RoutineRunMedia } from "@/providers/known-pictures/known-pictures";

import { formatWhen, getWeekStart } from "../../dates";
import { useReader } from "../../useReader";
import type { useTeamExpertTab } from "../../useTeamExpertTab";
import { useLatestRuns, useRunCount } from "../../useTeamRuns";
import { RunSign } from "../RunsTab/components/RunSign";
import { describeWeek, nameRun } from "../RunsTab/helpers";

interface Props {
  expert: TeamExpert;
  onOpenTab: ReturnType<typeof useTeamExpertTab>["openTab"];
}

/** How many runs there were this week. */
export function RunsTile({ expert, onOpenTab }: Props) {
  const { timeZone, isTimeZoneKnown } = useReader(expert.organization_id);
  const { data: week, isError } = useRunCount(
    expert,
    getWeekStart({ timeZone }),
    isTimeZoneKnown,
  );
  return (
    <StatTile
      label="Runs this week"
      icon={PlayIcon}
      value={week?.runs ?? null}
      detail={week ? describeWeek(week) : isError ? "Couldn't load" : undefined}
      isLoading={!week && !isError}
      onOpen={() => onOpenTab("runs")}
    />
  );
}

/** The latest runs: each opens on the Runs tab. */
export function LatestRuns({ expert, onOpenTab }: Props) {
  const { runs, isError } = useLatestRuns(expert);
  const { timeZone } = useReader(expert.organization_id);
  return (
    <RoutineRunMedia>
      <OverviewCard title="Latest runs">
        {runs === null && !isError ? (
          <Skeleton className="h-28 w-full rounded-lg" />
        ) : null}
        {runs === null && isError ? (
          <Text variant="small" tone="muted">
            Couldn&apos;t load {expert.name}&apos;s runs.
          </Text>
        ) : null}
        {runs?.length === 0 ? (
          <Text variant="small" tone="muted">
            No runs yet
          </Text>
        ) : null}
        {runs && runs.length > 0 ? (
          <ul className="divide-y divide-separator">
            {runs.map((run) => (
              <li key={run.id}>
                <button
                  type="button"
                  onClick={() =>
                    onOpenTab("runs", run.session_id ? { run: run.id } : {})
                  }
                  className="flex w-full items-center gap-3 rounded-md py-2.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  <RunSign run={run} />
                  <Text
                    as="span"
                    variant="body"
                    tone="primary"
                    className="min-w-0 flex-1 truncate"
                  >
                    {nameRun(run)}
                    {/* Else only its sign says so. */}
                    {run.status === "running" ? (
                      <span className="sr-only"> is running now</span>
                    ) : null}
                  </Text>
                  <Text
                    as="span"
                    variant="small"
                    tone="muted"
                    className="shrink-0"
                  >
                    {formatWhen(new Date(run.started_at), { timeZone })}
                  </Text>
                </button>
              </li>
            ))}
          </ul>
        ) : null}
      </OverviewCard>
    </RoutineRunMedia>
  );
}
