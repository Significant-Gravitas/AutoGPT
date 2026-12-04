import { type ReactNode, useId, useState } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { getHeading, needsAnswer } from "../../helpers";
import { liveTeam } from "../../teamHelpers";
import type { HomeTasksCallbacks, HomeTasksView } from "../../types";
import { FOCUS_HEADING, useCardQueue } from "../../useCardQueue";
import { useFocusOnMount } from "../../useFocusOnMount";
import { useHomeSheets } from "../../useHomeSheets";
import { CardStack } from "../CardStack/CardStack";
import { CardStepper } from "../CardStepper/CardStepper";
import { StepDots } from "../CardStepper/StepDots";
import { Confirmation } from "../Confirmation/Confirmation";
import { CurrentCard } from "../CurrentCard/CurrentCard";
import { ExpertSheet } from "../ExpertSheet/ExpertSheet";
import { TaskListSheet } from "../TaskListSheet/TaskListSheet";
import { WorkLinks } from "../TaskListSheet/WorkLinks";
import { QuietDayCard } from "../QuietDayCard/QuietDayCard";
import { StarterSection } from "../StarterCard/StarterSection";
import { TeamRow } from "../TeamRow/TeamRow";
import { getReceiptHeading } from "../TrialReceipt/helpers";
import { TrialReceipt } from "../TrialReceipt/TrialReceipt";
import { useTrialReceipt } from "../../useTrialReceipt";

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
  const queue = useCardQueue(view.cards, callbacks, {
    isCovered: Boolean(trial.receipt),
  });
  const team = liveTeam(view.team, queue.open);
  const sheets = useHomeSheets({ ...view, team }, queue.open, callbacks);
  const [isNewIdea, setIsNewIdea] = useState(false);
  const heading = trial.receipt
    ? getReceiptHeading(trial.receipt)
    : getHeading(view, queue.open);
  useFocusOnMount(headingId, queue.focusFor(FOCUS_HEADING));
  useFocusOnMount(headingId, trial.focus);
  const current = trial.receipt ? null : queue.current;
  const showStarter = !current && Boolean(view.starter?.starters.length);
  const stepProps = {
    open: queue.open,
    currentId: current?.id ?? "",
    doneCount: queue.doneCount,
    isSkipped: queue.isSkipped,
    onSelect: (id: string) => queue.select(id),
    onPick: (id: string) => queue.select(id, { focusCard: true }),
  };

  function anotherIdea() {
    setIsNewIdea(true);
    callbacks.onAnotherIdea();
  }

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
      {trial.receipt ? (
        <CardStack cardKey="trial-receipt" behind={0}>
          <TrialReceipt
            receipt={trial.receipt}
            hasWaiting={queue.open.some(needsAnswer)}
            startingId={view.startingId ?? null}
            canStart={view.canStart ?? true}
            onKeep={trial.keep}
            onShowWaiting={trial.showWaiting}
            onStart={callbacks.onAcceptStarter}
            onMessageOtto={() => callbacks.onMessageExpert?.(null)}
            onOpenFinished={(task) => callbacks.onOpenFinishedTask?.(task)}
            onOpenScheduled={(task) => callbacks.onOpenScheduledTask?.(task)}
            onSeeAllFinished={sheets.openFinished}
          />
        </CardStack>
      ) : current ? (
        <CardStack
          cardKey={current.id}
          behind={Math.min(queue.open.length - 1, 2)}
        >
          <CurrentCard
            key={current.id}
            card={current}
            handlers={queue.handlers}
            isSkipped={queue.isSkipped(current)}
            canSkip={queue.open.length > 1}
            stepDots={<StepDots {...stepProps} />}
            autoFocus={queue.focusFor(current.id)}
          />
        </CardStack>
      ) : showStarter && view.starter ? (
        <StarterSection
          starters={view.starter}
          startingId={view.startingId ?? null}
          canStart={view.canStart ?? true}
          onStart={callbacks.onAcceptStarter}
        />
      ) : view.idea ? (
        <div className="mb-4 rounded-3xl @min-[580px]:max-w-[35rem]">
          <QuietDayCard
            key={view.idea.id}
            idea={view.idea}
            isStarting={view.startingId === view.idea.id}
            canStart={view.canStart ?? true}
            hasAnother={view.hasAnotherIdea ?? true}
            autoFocus={isNewIdea ? "if-lost" : null}
            onStart={callbacks.onStartIdea}
            onAnother={anotherIdea}
          />
        </div>
      ) : null}
      {attention?.(queue.open.some(needsAnswer))}
      <TeamRow team={team} onOpenMember={sheets.openMember} />
      {showStarter && !trial.receipt ? null : (
        <WorkLinks
          // The receipt lists the work itself, except below 580 px.
          className={trial.receipt ? "@min-[580px]:hidden" : undefined}
          finished={view.finishedThisWeek}
          scheduled={view.scheduled.length}
          onOpenFinished={sheets.openFinished}
          onOpenScheduled={sheets.openScheduled}
        />
      )}
      <ExpertSheet
        member={sheets.member}
        cards={sheets.memberCards}
        scheduled={sheets.memberScheduled}
        handlers={queue.sheetHandlers}
        onClose={sheets.closeMember}
        onMessage={sheets.messageMember}
        onCloseAutoFocus={sheets.giveFocusBack}
      />
      <TaskListSheet
        isOpen={sheets.isFinishedOpen}
        onOpenChange={sheets.setIsFinishedOpen}
        onCloseAutoFocus={sheets.giveFocusBack}
        title="Finished this week"
        description="Tasks your team finished this week"
        empty="Nothing finished this week yet."
        rows={view.finished}
        onOpenRow={callbacks.onOpenFinishedTask}
      />
      <TaskListSheet
        isOpen={sheets.isScheduledOpen}
        onOpenChange={sheets.setIsScheduledOpen}
        onCloseAutoFocus={sheets.giveFocusBack}
        title="Always on"
        description="Repeating tasks, with when each runs next"
        note="Repeating tasks. One row each, however often they run."
        empty="Nothing repeats yet."
        rows={view.scheduled}
        onOpenRow={callbacks.onOpenScheduledTask}
      />
    </div>
  );
}
