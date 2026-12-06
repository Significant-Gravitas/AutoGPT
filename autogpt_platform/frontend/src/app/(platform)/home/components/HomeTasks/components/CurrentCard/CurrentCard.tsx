import type { ReactNode } from "react";
import type { HomeTaskCardView } from "../../types";
import type { HomeTaskCardHandlers } from "../../handlerTypes";
import type { AutoFocus } from "../../useFocusOnMount";
import { AskCard } from "../AskCard/AskCard";
import { ResultCard } from "../ResultCard/ResultCard";

interface Props {
  card: HomeTaskCardView;
  handlers: HomeTaskCardHandlers;
  isSkipped: boolean;
  canSkip: boolean;
  stepDots: ReactNode;
  /** After an answer, focus lands on this card's heading. */
  autoFocus: AutoFocus;
}

/** The card at the front, drawn for its kind. Keyed by id by its parent;
 *  what the person ticked and sent lives with the page, not here. */
export function CurrentCard({ card, canSkip, ...rest }: Props) {
  if (card.kind === "result") return <ResultCard card={card} {...rest} />;
  return <AskCard card={card} canSkip={canSkip} {...rest} />;
}
