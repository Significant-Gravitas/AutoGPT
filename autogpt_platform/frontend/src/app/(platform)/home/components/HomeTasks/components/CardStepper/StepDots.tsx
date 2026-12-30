import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { HomeTaskCardView } from "../../types";
import { CardList } from "./CardList";

const MAX_DOTS = 6;

interface Props {
  open: HomeTaskCardView[];
  currentId: string;
  doneCount: number;
  isSkipped: (card: HomeTaskCardView) => boolean;
  /** A pick from the list of every card; focus goes to the card. */
  onPick: (id: string) => void;
}

/** The stepper on a phone: dots in the card's top row that open the list. */
export function StepDots({
  open,
  currentId,
  doneCount,
  isSkipped,
  onPick,
}: Props) {
  const total = doneCount + open.length;
  if (total < 2 || !open.length) return null;
  const position = doneCount + open.findIndex((c) => c.id === currentId) + 1;

  return (
    <CardList
      open={open}
      currentId={currentId}
      doneCount={doneCount}
      isSkipped={isSkipped}
      onSelect={onPick}
      trigger={
        <button
          type="button"
          aria-label={`${position} of ${total}. See all cards`}
          className="-mr-1 flex shrink-0 items-center gap-1.5 self-stretch rounded-xl py-4 pr-1 pl-3 focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none @min-[580px]:hidden"
        >
          {total > MAX_DOTS ? (
            <Text
              as="span"
              variant="small"
              weight="medium"
              tone="secondary"
              tabular
            >
              {`${position} of ${total}`}
            </Text>
          ) : (
            Array.from({ length: total }, (_, index) => (
              <span
                key={index}
                aria-hidden
                className={cn(
                  "h-1.5 rounded-pill",
                  index + 1 === position ? "w-4.5 bg-action" : "w-1.5",
                  index + 1 < position && "bg-fill-strong",
                  index + 1 > position && "bg-fill-medium",
                )}
              />
            ))
          )}
        </button>
      }
    />
  );
}
