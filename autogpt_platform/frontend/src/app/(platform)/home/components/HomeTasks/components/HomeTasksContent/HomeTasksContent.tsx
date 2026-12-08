import { type ReactNode, useId } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { getHeading, needsAnswer, placeOf } from "../../helpers";
import { liveTeam, waitingNames, workingNames } from "../../teamHelpers";
import type { HomeTasksView } from "../../types";
import type { HomeTasksCallbacks } from "../../handlerTypes";
import { useCardQueue } from "../../useCardQueue";
import { useCardShown } from "../../useCardShown";
import { useFocusOnMount } from "../../useFocusOnMount";
import { FOCUS_HEADING } from "../../useFrontCard";
import { useHomeSheets } from "../../useHomeSheets";
import { useTrialReceipt } from "../../useTrialReceipt";
import { CardStepper } from "../CardStepper/CardStepper";
import { StepDots } from "../CardStepper/StepDots";
import { Confirmation } from "../Confirmation/Confirmation";
import { ExpertSheet } from "../ExpertSheet/ExpertSheet";
import { HomeLead } from "../HomeLead/HomeLead";
import { getWorkLists } from "../TaskListSheet/helpers";
import { TaskListSheet } from "../TaskListSheet/TaskListSheet";
import { WorkLinks } from "../TaskListSheet/WorkLinks";
import { TeamRow } from "../TeamRow/TeamRow";
import { getReceiptHeading } from "../TrialReceipt/helpers";

interface Props {
  view: HomeTasksView;
  callbacks: HomeTasksCallbacks;
  /** What else needs the customer, under the card; told whether a card
   *  above it is waiting on an answer (a result asks nothing). */
  attention?: (hasCardAbove: boolean) => ReactNode;
}

export function HomeTasksContent({ view, callbacks, attention }: Props) {
  const headingId = useId();
  const trial = useTrialReceipt(view.receipt);
  const queue = useCardQueue(view.cards, callbacks);
  const team = liveTeam(
    view.team,
    queue.open,
    queue.answeredSince(view.readAt),
  );
  const sheets = useHomeSheets({ ...view, team }, queue.open, callbacks);
  const receipt = trial.receipt;
  // While the receipt leads, no card is on screen, so none is reported
  // shown (a result's is what marks it seen) and none asks above the rows.
  const current = receipt ? null : queue.current;
  useCardShown(current, (card) =>
    callbacks.onCardShown?.(card, placeOf(card, queue.open)),
  );
  const needs = queue.open.filter(needsAnswer);
  const waiting = needs.length;
  const working = workingNames(team);
  const heading = receipt
    ? getReceiptHeading(receipt, {
        waiting,
        waitingOn: waitingNames(needs),
        working,
      })
    : getHeading({ ...view, team }, queue.open, queue.isSkipped);
  const lists = getWorkLists(view, receipt);
  useFocusOnMount(headingId, queue.focusFor(FOCUS_HEADING));
  useFocusOnMount(headingId, trial.focus);
  const showStarter = !current && Boolean(view.starter?.starters.length);
  const stepProps = {
    open: queue.open,
    currentId: current?.id ?? "",
    doneCount: queue.doneCount,
    isSkipped: queue.isSkipped,
    onSelect: (id: string) => queue.select(id),
    onPick: (id: string) => queue.select(id, { focusCard: true }),
  };

  return (
    <div>
      <header className="mb-3.5 flex flex-wrap items-end justify-between gap-x-3.5 gap-y-3 px-0.5">
        <div className="min-w-0 flex-1 basis-48">
          <Text
            id={headingId}
            tabIndex={-1}
            as="h2"
            variant="h4"
            tone="primary"
          >
            {heading.title}
          </Text>
          <Text
            variant="body-md"
            tone="secondary"
            className="mt-0.5 text-pretty"
          >
            {heading.line}
          </Text>
        </div>
        {current ? <CardStepper {...stepProps} /> : null}
      </header>
      <Confirmation confirmation={trial.confirmation ?? queue.confirmation} />
      <HomeLead
        view={view}
        callbacks={callbacks}
        queue={queue}
        trial={trial}
        current={current}
        showStarter={showStarter}
        stepDots={<StepDots {...stepProps} />}
        waiting={waiting}
        working={working}
        onSeeAllFinished={sheets.openFinished}
        onSeeAllScheduled={sheets.openScheduled}
      />
      {attention?.(!receipt && waiting > 0)}
      <TeamRow team={team} onOpenMember={sheets.openMember} />
      {showStarter && !receipt ? null : (
        <WorkLinks
          // The receipt lists the work itself, except below 580 px.
          className={receipt ? "@min-[580px]:hidden" : undefined}
          finished={lists.finished.count}
          scheduled={lists.scheduled.count}
          period={receipt ? "trial" : "week"}
          onOpenFinished={sheets.openFinished}
          onOpenScheduled={sheets.openScheduled}
        />
      )}
      <ExpertSheet
        member={sheets.member}
        cards={sheets.memberCards}
        scheduled={sheets.memberScheduled}
        finished={sheets.memberFinished}
        handlers={queue.sheetHandlers}
        onOpenWorking={callbacks.onOpenWorkingTask}
        onOpenScheduled={callbacks.onOpenScheduledTask}
        onOpenFinished={callbacks.onOpenFinishedTask}
        onClose={sheets.closeMember}
        onMessage={sheets.messageMember}
        onCloseAutoFocus={sheets.giveFocusBack}
      />
      <TaskListSheet
        {...lists.finished.sheet}
        isOpen={sheets.isFinishedOpen}
        onOpenChange={sheets.setIsFinishedOpen}
        onCloseAutoFocus={sheets.giveFocusBack}
        onOpenRow={callbacks.onOpenFinishedTask}
      />
      <TaskListSheet
        {...lists.scheduled.sheet}
        isOpen={sheets.isScheduledOpen}
        onOpenChange={sheets.setIsScheduledOpen}
        onCloseAutoFocus={sheets.giveFocusBack}
        onOpenRow={callbacks.onOpenScheduledTask}
      />
    </div>
  );
}
