import { Text } from "@/components/atoms/Text/Text";
import type { HomeTaskCardView } from "../../types";
import { CardList } from "./CardList";
import {
  getStepName,
  getStepNumber,
  getVisibleSteps,
  moveFocusWithKeys,
} from "./helpers";
import { StepChip } from "./StepChip";

interface Props {
  open: HomeTaskCardView[];
  currentId: string;
  doneCount: number;
  isSkipped: (card: HomeTaskCardView) => boolean;
  onSelect: (id: string) => void;
  /** A pick from the list of every card; focus goes to the card. */
  onPick: (id: string) => void;
}

/** Numbered steps between the cards: three show, the rest behind "+N". */
export function CardStepper({
  open,
  currentId,
  doneCount,
  isSkipped,
  onSelect,
  onPick,
}: Props) {
  const total = doneCount + open.length;
  if (total < 2 || !open.length) return null;
  const visible = getVisibleSteps(open, currentId);
  const more = open.length - visible.length;

  return (
    <div
      role="group"
      aria-label="Cards"
      onKeyDown={(event) =>
        moveFocusWithKeys(event, { next: "ArrowRight", prev: "ArrowLeft" })
      }
      className="hidden flex-wrap justify-end gap-2 @min-[580px]:flex"
    >
      {doneCount > 0 ? <StepChip isDone label={`${doneCount} done`} /> : null}
      {visible.map((card) => {
        const number = getStepNumber(open, card, doneCount);
        return (
          <StepChip
            key={card.id}
            number={number}
            label={card.label}
            name={getStepName(number, total, card.label, card.title)}
            isCurrent={card.id === currentId}
            onClick={() => onSelect(card.id)}
          />
        );
      })}
      {more > 0 ? (
        <CardList
          open={open}
          currentId={currentId}
          doneCount={doneCount}
          isSkipped={isSkipped}
          onSelect={onPick}
          trigger={
            <button
              type="button"
              aria-label={`${more} more ${more === 1 ? "card" : "cards"}. See all`}
              className="inline-flex h-9 shrink-0 items-center rounded-pill border border-border-base bg-surface px-3.5 transition-colors duration-fast hover:border-border-strong focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none motion-reduce:transition-none"
            >
              <Text as="span" variant="body" weight="medium" tone="secondary">
                {`+${more}`}
              </Text>
            </button>
          }
        />
      ) : null}
    </div>
  );
}
