"use client";

import { cn } from "@/lib/utils";
import { useRef } from "react";
import { useChatTasks } from "../../ChatTasksContext";
import type { PlacedCard } from "../../placement";
import { useHoldEndThroughResize } from "../../useHoldEndThroughResize";
import { ChatPointerCard } from "../ChatPointerCard/ChatPointerCard";
import { ChatTaskCard } from "../ChatTaskCard/ChatTaskCard";

interface Props {
  cards: PlacedCard[];
  className?: string;
}

/** The task cards that follow a row, in the order their tasks began. */
export function PlacedCards({ cards, className }: Props) {
  const tasks = useChatTasks();
  const ref = useRef<HTMLDivElement>(null);
  useHoldEndThroughResize(ref);
  return (
    <div
      ref={ref}
      className={cn(
        "flex flex-col",
        tasks?.compact ? "mt-4 gap-4" : "mt-6 gap-6",
        className,
      )}
    >
      {cards.map((card) =>
        card.kind === "task" ? (
          <ChatTaskCard
            key={card.view.id}
            view={card.view}
            filesAbove={card.filesAbove}
          />
        ) : (
          <ChatPointerCard key={card.view.id} view={card.view} />
        ),
      )}
    </div>
  );
}
