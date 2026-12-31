import type { KeyboardEvent, ReactNode } from "react";

import { isKey } from "@/lib/keyboard";

interface Props {
  "aria-labelledby": string;
  children: ReactNode;
}

/** A bordered set of `TeamChoice`s, of which one is picked. The arrow keys
 *  pick the next one, so only the picked one is a stop for Tab. */
export function ChoiceGroup({ children, ...props }: Props) {
  function handleKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const step = isKey(event, "ArrowDown", "ArrowRight")
      ? 1
      : isKey(event, "ArrowUp", "ArrowLeft")
        ? -1
        : 0;
    if (step === 0) return;
    const choices = [
      ...event.currentTarget.querySelectorAll<HTMLElement>('[role="radio"]'),
    ];
    const current = choices.indexOf(event.target as HTMLElement);
    if (current === -1) return;
    event.preventDefault();
    const next = choices[(current + step + choices.length) % choices.length];
    next.focus();
    next.click();
  }

  return (
    <div
      {...props}
      role="radiogroup"
      onKeyDown={handleKeyDown}
      className="flex flex-col rounded-xl border border-border-base p-1"
    >
      {children}
    </div>
  );
}
