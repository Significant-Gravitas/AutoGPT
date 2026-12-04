"use client";

import type { ReactNode } from "react";
import { useChatTasks } from "../../ChatTasksContext";
import { ChatTaskQuote } from "../ChatTaskQuote/ChatTaskQuote";
import { PlacedCards } from "../PlacedCards/PlacedCards";

interface Props {
  /** The transcript row's id. */
  rowId: string;
  children: ReactNode;
}

/** One transcript row with what tasks add to it: the quote of where its
 *  task started above an Expert's update, and the cards of the tasks whose
 *  reply this row is. A row with neither renders as it always has. The row
 *  keeps its place among the three, so it stays mounted as they come. */
export function TaskRowFrame({ rowId, children }: Props) {
  const tasks = useChatTasks();
  const quote = tasks?.quotes.get(rowId);
  const cards = tasks?.placement.after.get(rowId);
  return (
    <>
      {quote ? <ChatTaskQuote quote={quote} /> : null}
      {children}
      {cards ? <PlacedCards cards={cards} /> : null}
    </>
  );
}
