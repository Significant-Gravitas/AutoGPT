import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { TabHeading } from "../TabHeading";
import { RoutineDialogs } from "./components/RoutineDialogs";
import { RoutineRow } from "./components/RoutineRow";
import { RoutineSheet } from "./components/RoutineSheet";
import { sayNothingRuns } from "./helpers";
import { useGoneRoutine } from "./useGoneRoutine";
import type { RoutineManaging } from "./useRoutineManaging";
import { useRoutinesTab } from "./useRoutinesTab";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  orgName: string;
  canManage: boolean;
  managing: RoutineManaging;
}

/** The work the expert does at set times. */
export function RoutinesTab({
  expert,
  team,
  orgName,
  canManage,
  managing,
}: Props) {
  const { name } = expert;
  const tab = useRoutinesTab({
    expert,
    teamName: team.name,
    orgName,
    canManage,
  });
  const gone = useGoneRoutine(tab, managing);
  const { offReason, stoppedPlan } = useOrgWork(expert.organization_id);
  const nothingRuns = sayNothingRuns(expert, stoppedPlan, orgName);
  // Null for somebody who only reads.
  const manage = canManage ? { ...managing, offReason } : null;
  const { routines } = tab;
  const emptyLine = canManage
    ? `A routine is work ${name} does at set times. Everyone in ${nameInSentence(team.name)} can read what comes of it.`
    : tab.managers;
  const { dialog } = managing;
  // Not about one that was removed meanwhile.
  const isDialogOpen =
    dialog !== null && (!("id" in dialog) || tab.find(dialog.id) !== null);

  return (
    <section
      aria-label="Routines"
      className="flex max-w-[46rem] flex-col gap-2"
    >
      <TabHeading
        title="Routines"
        count={routines?.length}
        line={`Work ${name} does at set times`}
        action={
          manage ? (
            <ReadOnlyReasonTooltip reason={offReason}>
              <Button
                variant="secondary"
                size="small"
                leadingIcon={PlusSignIcon}
                className="max-sm:min-w-0"
                disabled={offReason !== null}
                onClick={managing.add}
              >
                <span className="max-sm:sr-only">Add a routine</span>
              </Button>
            </ReadOnlyReasonTooltip>
          ) : null
        }
      />
      {routines === null && !tab.isError ? (
        <Skeleton className="h-40 w-full rounded-2xl" />
      ) : null}
      {routines === null && tab.isError ? (
        <div role="alert" className="flex items-center gap-3 px-1.5">
          <Text variant="body" tone="muted">
            Couldn&apos;t load {name}&apos;s routines.
          </Text>
          <Button variant="secondary" size="small" onClick={tab.retry}>
            Try again
          </Button>
        </div>
      ) : null}
      {routines?.length === 0 ? (
        <div className="flex flex-col gap-1 rounded-2xl bg-surface p-8 text-center smooth-shadow-ring-sm">
          <Text variant="body" weight="medium" tone="primary">
            No routines yet
          </Text>
          {emptyLine ? (
            <Text variant="small" tone="secondary">
              {emptyLine}
            </Text>
          ) : null}
        </div>
      ) : null}
      {routines && routines.length > 0 ? (
        <div className="overflow-hidden rounded-2xl bg-surface smooth-shadow-ring-sm">
          {nothingRuns ? (
            <Text variant="small" tone="muted" className="mx-4 mt-3 mb-1">
              {nothingRuns}.
            </Text>
          ) : null}
          <ul className="divide-y divide-separator">
            {routines.map((shown) => (
              <RoutineRow
                key={shown.routine.id}
                shown={shown}
                expertName={name}
                manage={manage}
                onOpen={() => tab.openRoutine(shown.routine.id)}
              />
            ))}
          </ul>
        </div>
      ) : null}
      <RoutineSheet
        // A dialog about it takes its place, and gives it back.
        shown={isDialogOpen ? null : tab.open}
        expert={expert}
        timeZone={tab.timeZone}
        onRetryConnections={tab.retryConnections}
        manage={manage}
        onClose={() => tab.open && tab.closeRoutine(tab.open.routine.id)}
      />
      {manage ? (
        <RoutineDialogs
          tab={tab}
          managing={managing}
          gone={gone}
          expertName={name}
          offReason={offReason}
        />
      ) : null}
    </section>
  );
}
