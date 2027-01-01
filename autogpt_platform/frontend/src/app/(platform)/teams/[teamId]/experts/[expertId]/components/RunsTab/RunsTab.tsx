import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import { useEffect, useRef } from "react";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { RoutineRunMedia } from "@/providers/known-pictures/known-pictures";

import { TabHeading } from "../TabHeading";
import { LoadFailure } from "./components/LoadFailure";
import { RunNotice } from "./components/RunNotice";
import { RunRow } from "./components/RunRow";
import { RunView } from "./components/RunView";
import { type RunsTabState, useRunsTab } from "./useRunsTab";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  /** From the Overview, where the page may have been scrolled, not by a link. */
  isOpenedHere: boolean;
}

/** What came of the expert's routines. On a computer the list with a run open
 *  beside it, else one or the other. */
export function RunsTab({ expert, team, isOpenedHere }: Props) {
  const tab = useRunsTab(expert);
  const ref = useRef<HTMLElement>(null);
  const isPressedRef = useRef(isOpenedHere);
  const { open, isBeside } = tab;
  const teamName = nameInSentence(team.name);
  const isLooking = tab.sought === "looking";
  // A list that can't be read at all says so itself.
  const isNotice =
    tab.sought !== null && !(tab.sought === "failed" && tab.runs === null);
  const isListShown = isBeside || !(open || isLooking);

  function openRun(id: string) {
    tab.openRun(id);
    isPressedRef.current = true;
  }

  // The run takes the list's place, under the row of tabs. Only once it is
  // drawn: a short list leaves the page no room to scroll that far.
  useEffect(() => {
    if (!open || isBeside || !isPressedRef.current) return;
    isPressedRef.current = false;
    const tab = ref.current
      ?.closest('[role="tabpanel"]')
      ?.getAttribute("aria-labelledby");
    if (!tab) return;
    document
      .getElementById(tab)
      ?.closest('[role="tablist"]')
      ?.scrollIntoView?.({ block: "start" });
  }, [open, isBeside]);

  const view = open ? (
    <RunView
      key={open.id}
      run={open}
      expert={expert}
      teamName={teamName}
      timeZone={tab.timeZone}
      usage={tab.usageOf(open)}
    />
  ) : null;
  const notice = isNotice ? <RunNotice tab={tab} /> : null;

  return (
    <RoutineRunMedia>
      <section
        ref={ref}
        aria-label="Runs"
        className="flex flex-col gap-5 lg:flex-row lg:items-start"
      >
        {isBeside ? null : notice}
        {isListShown ? (
          <div className="flex flex-col gap-2 lg:w-[23rem] lg:shrink-0">
            <div className="lg:hidden">
              <TabHeading
                title="Runs"
                line={`Everyone in ${teamName} can read these`}
              />
            </div>
            {tab.isOneRoutine ? (
              <div className="flex items-center justify-between gap-2 px-1.5">
                <Text
                  variant="small"
                  tone="secondary"
                  className="min-w-0 truncate"
                >
                  {tab.routineTitle
                    ? `Only “${tab.routineTitle}”`
                    : "Only one routine"}
                </Text>
                <Button variant="link" size="inline-xs" onClick={tab.showAll}>
                  Show all
                </Button>
              </div>
            ) : null}
            <RunList tab={tab} expertName={expert.name} onOpen={openRun} />
          </div>
        ) : null}
        {(view || notice) && isBeside ? (
          <div className="min-w-0 flex-1 rounded-2xl bg-surface p-6 smooth-shadow-ring-sm">
            {view ?? notice}
          </div>
        ) : null}
        {view && !isBeside ? (
          <div className="flex min-h-dvh flex-col items-start gap-4">
            <Button
              variant="ghost"
              size="small"
              leadingIcon={ArrowLeft02Icon}
              onClick={() => tab.openRun(null)}
            >
              All runs
            </Button>
            {view}
          </div>
        ) : null}
      </section>
    </RoutineRunMedia>
  );
}

interface ListProps {
  tab: RunsTabState;
  expertName: string;
  onOpen: (id: string) => void;
}

function RunList({ tab, expertName, onOpen }: ListProps) {
  const { runs, open, isBeside } = tab;
  if (runs === null && tab.isError) {
    return (
      <LoadFailure className="px-1.5" onRetry={tab.retry}>
        Couldn&apos;t load {expertName}&apos;s runs.
      </LoadFailure>
    );
  }
  if (runs === null) return <Skeleton className="h-60 w-full rounded-2xl" />;
  if (runs.length === 0) {
    return (
      <div className="flex flex-col gap-1 rounded-2xl bg-surface p-8 text-center smooth-shadow-ring-sm">
        <Text variant="body" weight="medium" tone="primary">
          No runs yet
        </Text>
        <Text variant="small" tone="secondary">
          When a routine has run, what {expertName} found shows here.
        </Text>
      </div>
    );
  }
  return (
    <>
      <ul className="divide-y divide-separator overflow-hidden rounded-2xl bg-surface smooth-shadow-ring-sm">
        {runs.map((run) => (
          <RunRow
            key={run.id}
            run={run}
            timeZone={tab.timeZone}
            isOpen={isBeside && run.id === open?.id}
            onOpen={() => onOpen(run.id)}
          />
        ))}
      </ul>
      {/* While a named run is looked for, its notice says so. */}
      {tab.isOlderError && tab.sought !== "failed" ? (
        <LoadFailure
          className="mt-1 px-1.5"
          isRetrying={tab.isLoadingOlder}
          onRetry={tab.showOlder}
        >
          Couldn&apos;t load older runs.
        </LoadFailure>
      ) : tab.hasOlder ? (
        <Button
          variant="link"
          size="inline-xs"
          className="mt-1 self-start"
          loading={tab.isLoadingOlder}
          onClick={tab.showOlder}
        >
          Show older runs
        </Button>
      ) : null}
    </>
  );
}
