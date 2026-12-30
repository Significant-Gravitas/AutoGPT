import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { useId, useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";
import type { HomeTaskCardView } from "../../types";
import { StepsPane } from "../StepsPane/StepsPane";

interface Props {
  card: HomeTaskCardView;
  disabled: boolean;
  onOpenInChat: () => void;
}

/** "What I did", which opens the task's steps in place, beside the quiet
 *  "Open in chat". A task with no steps has only the link. */
export function WhatIDid({ card, disabled, onOpenInChat }: Props) {
  const [isOpen, setIsOpen] = useState(false);
  const stepsId = useId();
  const work = card.work?.kind === "steps" ? card.work : null;

  return (
    <div className="flex flex-col gap-2">
      <div className="-ml-3 flex flex-wrap justify-start gap-1">
        {work ? (
          <Button
            variant="ghost"
            size="small"
            tone="quiet"
            className="min-w-0"
            aria-expanded={isOpen}
            aria-controls={isOpen ? stepsId : undefined}
            rightIcon={
              <Icon
                icon={ArrowDown01Icon}
                size={16}
                motion="transform"
                className={cn("shrink-0", isOpen && "rotate-180")}
                aria-hidden
              />
            }
            onClick={() => setIsOpen((open) => !open)}
          >
            What I did
          </Button>
        ) : null}
        <Button
          variant="ghost"
          size="small"
          tone="quiet"
          className="min-w-0"
          disabled={disabled}
          onClick={onOpenInChat}
        >
          Open in chat
        </Button>
      </div>
      {work && isOpen ? (
        <div id={stepsId} className="rounded-xl bg-surface-muted px-4 py-3">
          <StepsPane steps={work.steps} note={work.note} />
        </div>
      ) : null}
    </div>
  );
}
