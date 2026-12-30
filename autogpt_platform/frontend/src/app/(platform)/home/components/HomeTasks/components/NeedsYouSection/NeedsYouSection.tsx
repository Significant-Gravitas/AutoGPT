import type { ComponentProps, ReactNode } from "react";
import { CARD_GRID } from "../../helpers";
import type { HomeTaskCardView } from "../../types";
import type { useCardQueue } from "../../useCardQueue";
import { AskCard } from "../AskCard/AskCard";
import { hasWorkPane } from "../AskCard/helpers";
import { CardStack } from "../CardStack/CardStack";
import { CardStepper } from "../CardStepper/CardStepper";
import { StepDots } from "../CardStepper/StepDots";
import { HomeSection } from "../HomeSection/HomeSection";

interface Props {
  queue: ReturnType<typeof useCardQueue>;
  /** The decision in front; null while the receipt leads. */
  current: HomeTaskCardView | null;
  /** What else needs the customer, as the old Home's rows. */
  attention?: ReactNode;
  attentionCount: number;
  stepProps: ComponentProps<typeof CardStepper>;
}

/** Needs you: one decision at a time, with steps to the others, then the
 *  old Home's rows. The decision sits in the grid Ready for you uses: a
 *  card with work beside its ask spans both columns, one with none takes
 *  one, as a result does. Left out when nothing needs the person. */
export function NeedsYouSection({
  queue,
  current,
  attention,
  attentionCount,
  stepProps,
}: Props) {
  const decisions = current ? queue.decisions.length : 0;
  if (!current && attentionCount === 0) return null;
  return (
    <HomeSection
      title="Needs you"
      count={String(decisions + attentionCount)}
      end={current ? <CardStepper {...stepProps} /> : null}
    >
      <div className="flex flex-col gap-4">
        {current ? (
          <div className={CARD_GRID}>
            <div
              data-slot="card-cell"
              className={
                hasWorkPane(current) ? "@min-[780px]:col-span-2" : undefined
              }
            >
              <CardStack
                cardKey={current.id}
                behind={Math.min(decisions - 1, 2)}
              >
                <AskCard
                  key={current.id}
                  card={current}
                  handlers={queue.handlers}
                  isSkipped={queue.isSkipped(current)}
                  canSkip={decisions > 1}
                  stepDots={<StepDots {...stepProps} />}
                  autoFocus={queue.focusFor(current.id)}
                />
              </CardStack>
            </div>
          </div>
        ) : null}
        {attention}
      </div>
    </HomeSection>
  );
}
