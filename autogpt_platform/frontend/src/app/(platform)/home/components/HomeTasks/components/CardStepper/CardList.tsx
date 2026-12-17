import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { Text } from "@/components/atoms/Text/Text";
import { useId, useRef, useState, type ReactElement } from "react";
import type { HomeTaskCardView } from "../../types";
import { CardTag } from "../CardTag/CardTag";
import { ExpertFace } from "../ExpertByline/ExpertByline";
import {
  getListName,
  getListTitle,
  getStepNumber,
  moveFocusWithKeys,
  revealRow,
} from "./helpers";

interface Props {
  trigger: ReactElement;
  open: HomeTaskCardView[];
  currentId: string;
  doneCount: number;
  isSkipped: (card: HomeTaskCardView) => boolean;
  onSelect: (id: string) => void;
}

/** Every waiting card in one list, behind "+N" or the phone's dots. */
export function CardList({
  trigger,
  open,
  currentId,
  doneCount,
  isSkipped,
  onSelect,
}: Props) {
  const [isOpen, setIsOpen] = useState(false);
  const headingId = useId();
  const movedCard = useRef(false);
  const total = doneCount + open.length;

  function pick(id: string) {
    movedCard.current = id !== currentId;
    onSelect(id);
    setIsOpen(false);
  }

  // A pick that brings another card to the front gives focus to that card,
  // not back to the trigger (on a phone the trigger leaves with the card it
  // sat on). Picking the card already in front changes nothing, so focus
  // goes back to the trigger, which stays.
  function onCloseAutoFocus(event: Event) {
    if (!movedCard.current) return;
    movedCard.current = false;
    event.preventDefault();
  }

  return (
    <Popover open={isOpen} onOpenChange={setIsOpen}>
      <PopoverTrigger asChild>{trigger}</PopoverTrigger>
      <PopoverContent
        variant="menu"
        onCloseAutoFocus={onCloseAutoFocus}
        align="end"
        collisionPadding={16}
        aria-labelledby={headingId}
        className="w-80 max-w-[calc(100vw-2rem)]"
      >
        <div className="p-1.5">
          <Text
            id={headingId}
            as="h2"
            variant="body-sm"
            weight="medium"
            tone="secondary"
            className="mx-2.5 mt-1.5 mb-1"
          >
            {getListTitle(open)}
          </Text>
          {/* Each row is as wide as the list, which scrolls and so clips
              anything drawn outside a row: the focus ring is drawn inside. */}
          <ul
            onKeyDown={(event) =>
              moveFocusWithKeys(event, { next: "ArrowDown", prev: "ArrowUp" })
            }
            className="flex max-h-[min(24rem,calc(var(--radix-popover-content-available-height)-3rem))] flex-col overflow-y-auto"
          >
            {open.map((card) => {
              const number = getStepNumber(open, card, doneCount);
              return (
                <li key={card.id}>
                  <button
                    type="button"
                    onClick={() => pick(card.id)}
                    onFocus={revealRow}
                    aria-current={card.id === currentId ? "step" : undefined}
                    aria-label={getListName(number, total, card)}
                    className="flex w-full min-w-0 items-center gap-2.5 rounded-xl px-2.5 py-2 text-left hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none focus-visible:ring-inset aria-[current=step]:bg-surface-muted"
                  >
                    <Text
                      as="span"
                      variant="small"
                      weight="semibold"
                      tabular
                      tone="secondary"
                      className="w-5 shrink-0 text-right"
                    >
                      {number}
                    </Text>
                    <ExpertFace expert={card.expert} size={24} />
                    <span className="flex min-w-0 flex-1 flex-col">
                      <Text
                        as="span"
                        variant="body"
                        weight="medium"
                        tone="primary"
                        className="line-clamp-2 break-words"
                      >
                        {card.title || card.label}
                      </Text>
                      <Text
                        as="span"
                        variant="small"
                        tone="secondary"
                        className="line-clamp-2 break-words"
                      >
                        {card.ask}
                      </Text>
                    </span>
                    {isSkipped(card) ? <CardTag>Skipped</CardTag> : null}
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      </PopoverContent>
    </Popover>
  );
}
