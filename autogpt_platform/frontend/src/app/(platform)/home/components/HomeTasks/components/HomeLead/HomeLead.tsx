import { useState } from "react";
import type { HomeTasksView } from "../../types";
import type { HomeTasksCallbacks } from "../../handlerTypes";
import type { useTrialReceipt } from "../../useTrialReceipt";
import { CardStack } from "../CardStack/CardStack";
import { QuietDayCard } from "../QuietDayCard/QuietDayCard";
import { StarterSection } from "../StarterCard/StarterSection";
import { TrialReceipt } from "../TrialReceipt/TrialReceipt";

interface Props {
  view: HomeTasksView;
  callbacks: HomeTasksCallbacks;
  trial: ReturnType<typeof useTrialReceipt>;
  showStarter: boolean;
  /** Every section is empty: one idea while it's quiet. */
  showIdea: boolean;
  /** Decisions wait behind the receipt. */
  waiting: number;
  /** Who is working on a task now, by name. */
  working: string[];
  onSeeAllFinished: (from: HTMLElement) => void;
  onSeeAllScheduled: (from: HTMLElement) => void;
}

/** What leads Home under its heading, first that applies: the trial
 *  receipt (the sections wait behind it), the first visit's starters, a
 *  quiet day's idea. Nothing while the sections have something. */
export function HomeLead({
  view,
  callbacks,
  trial,
  showStarter,
  showIdea,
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
      <div className="mt-5">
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
      </div>
    );
  }
  if (showStarter && view.starter) {
    return (
      <div className="mt-5">
        <StarterSection
          starters={view.starter}
          startingId={view.startingId ?? null}
          canStart={view.canStart ?? true}
          onStart={callbacks.onAcceptStarter}
        />
      </div>
    );
  }
  if (!showIdea || !view.idea) return null;
  return (
    <div className="mt-5 rounded-3xl @min-[580px]:max-w-[35rem]">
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
