import type { ComponentProps, ReactNode } from "react";
import type {
  HomeMotionTaskView,
  HomeScheduledTaskView,
  HomeTaskCardView,
} from "../../types";
import type { HomeTasksCallbacks } from "../../handlerTypes";
import type { useCardQueue } from "../../useCardQueue";
import type { CardStepper } from "../CardStepper/CardStepper";
import { EveryWeekList } from "../EveryWeekList/EveryWeekList";
import { repeatsCount } from "../EveryWeekList/helpers";
import { HomeSection } from "../HomeSection/HomeSection";
import { InMotionList } from "../InMotionList/InMotionList";
import { tasksCount } from "../InMotionList/helpers";
import { NeedsYouSection } from "../NeedsYouSection/NeedsYouSection";
import { ReadyForYouSection } from "../ReadyForYouSection/ReadyForYouSection";

interface Props {
  queue: ReturnType<typeof useCardQueue>;
  /** The decision in front; null while the receipt leads. */
  current: HomeTaskCardView | null;
  /** The trial receipt leads: only the old Home's rows show beside it. */
  isBehindReceipt: boolean;
  attention?: ReactNode;
  attentionCount: number;
  inMotion: HomeMotionTaskView[];
  scheduled: HomeScheduledTaskView[];
  callbacks: HomeTasksCallbacks;
  onResultShown: (card: HomeTaskCardView) => void;
  stepProps: ComponentProps<typeof CardStepper>;
}

/** Home's four sections, in a fixed order: Needs you, Ready for you, In
 *  motion, Every week. Each is left out when it has nothing in it. */
export function HomeSections({
  queue,
  current,
  isBehindReceipt,
  attention,
  attentionCount,
  inMotion,
  scheduled,
  callbacks,
  onResultShown,
  stepProps,
}: Props) {
  return (
    <>
      <NeedsYouSection
        queue={queue}
        current={current}
        attention={attention}
        attentionCount={attentionCount}
        stepProps={stepProps}
      />
      {isBehindReceipt ? null : (
        <>
          <ReadyForYouSection queue={queue} onShown={onResultShown} />
          {inMotion.length ? (
            <HomeSection title="In motion" count={tasksCount(inMotion.length)}>
              <InMotionList
                tasks={inMotion}
                onOpen={(task) => callbacks.onOpenWorkingTask?.(task)}
              />
            </HomeSection>
          ) : null}
          {scheduled.length ? (
            <HomeSection
              title="Every week"
              count={repeatsCount(scheduled.length)}
            >
              <EveryWeekList
                tasks={scheduled}
                onOpen={(task) => callbacks.onOpenScheduledTask?.(task)}
              />
            </HomeSection>
          ) : null}
        </>
      )}
    </>
  );
}
