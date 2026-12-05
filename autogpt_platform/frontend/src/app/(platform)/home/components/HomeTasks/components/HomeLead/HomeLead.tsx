import { type ReactNode, useState } from "react";
import type { HomeTaskCardView, HomeTasksView } from "../../types";
import type { HomeTasksCallbacks } from "../../handlerTypes";
import type { useCardQueue } from "../../useCardQueue";
import type { useTrialReceipt } from "../../useTrialReceipt";
import { CardStack } from "../CardStack/CardStack";
import { CurrentCard } from "../CurrentCard/CurrentCard";
import { QuietDayCard } from "../QuietDayCard/QuietDayCard";
import { StarterSection } from "../StarterCard/StarterSection";
import { TrialReceipt } from "../TrialReceipt/TrialReceipt";

interface Props {
  view: HomeTasksView;
  callbacks: HomeTasksCallbacks;
  queue: ReturnType<typeof useCardQueue>;
  trial: ReturnType<typeof useTrialReceipt>;
  /** The card in front; null while the receipt leads. */
  current: HomeTaskCardView | null;
  showStarter: boolean;
  stepDots: ReactNode;
  /** Cards that wait on an answer. */
  waiting: number;
  /** Who is working on a task now, by name. */
  working: string[];
  onSeeAllFinished: (from: HTMLElement) => void;
  onSeeAllScheduled: (from: HTMLElement) => void;
}

/** What leads Home under its heading, first that applies: the trial
 *  receipt, the card in front, the first visit's starters, a quiet day's
 *  idea. */
export function HomeLead({
  view,
  callbacks,
  queue,
  trial,
  current,
  showStarter,
  stepDots,
  waiting,
  working,
  onSeeAllFinished,
  onSeeAllScheduled,
}: Props) {
  const [isNewIdea, setIsNewIdea] = useState(false);

  function anotherIdea() {
    setIsNewIdea(true);
    callbacks.onAnotherIdea();
  }

  if (trial.receipt) {
    return (
      <CardStack cardKey="trial-receipt" behind={0}>
        <TrialReceipt
          receipt={trial.receipt}
          hasWaiting={waiting > 0}
          isUnderWay={working.length > 0 || waiting > 0}
          startingId={view.startingId ?? null}
          canStart={view.canStart ?? true}
          onKeep={() => trial.keep({ hasWaiting: waiting > 0 })}
          onShowWaiting={trial.showWaiting}
          onStart={callbacks.onAcceptStarter}
          onMessageOtto={() => callbacks.onMessageExpert?.(null)}
          onOpenFinished={(task) => callbacks.onOpenFinishedTask?.(task)}
          onOpenScheduled={(task) => callbacks.onOpenScheduledTask?.(task)}
          onSeeAllFinished={onSeeAllFinished}
          onSeeAllScheduled={onSeeAllScheduled}
        />
      </CardStack>
    );
  }
  if (current) {
    return (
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
          stepDots={stepDots}
          autoFocus={queue.focusFor(current.id)}
        />
      </CardStack>
    );
  }
  if (showStarter && view.starter) {
    return (
      <StarterSection
        starters={view.starter}
        startingId={view.startingId ?? null}
        canStart={view.canStart ?? true}
        onStart={callbacks.onAcceptStarter}
      />
    );
  }
  if (!view.idea) return null;
  return (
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
  );
}
