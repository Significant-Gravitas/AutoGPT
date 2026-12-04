import type { ReactNode } from "react";
import type { HomeTaskCardHandlers, HomeTaskCardView } from "../../types";
import { AskCard } from "../AskCard/AskCard";
import { ResultCard } from "../ResultCard/ResultCard";

interface Props {
  card: HomeTaskCardView;
  handlers: HomeTaskCardHandlers;
  isSkipped: boolean;
  canSkip: boolean;
  stepDots: ReactNode;
  /** After an answer, focus lands on this card's heading. */
  autoFocus: boolean;
}

/** The card at the front, drawn for its kind. Keyed by id by its parent,
 *  so ticks never carry over to the next card. */
export function CurrentCard({ card, ...rest }: Props) {
  if (card.kind === "result") return <ResultCard card={card} {...rest} />;
  return <AskCard card={card} {...rest} />;
}
