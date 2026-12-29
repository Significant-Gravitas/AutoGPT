"use client";

import { type ReactElement, useState } from "react";

import type { ExpertIdentity } from "@/app/(platform)/copilot/useExpertMap";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { getExpertTitle } from "@/services/experts/expert-role-label";

import { ChatFace } from "../ChatFace";

interface Props {
  experts: ExpertIdentity[];
  onPick: (expertID: string) => void;
  // The button that opens the list.
  children: ReactElement;
}

/** The experts the row had no room for: a menu under the button, or a drawer
 *  on a phone. */
export function MoreExperts({ experts, onPick, children }: Props) {
  const isLarge = isLargeScreen(useBreakpoint());
  const [isOpen, setIsOpen] = useState(false);
  const list = (
    <div className="flex flex-col">
      <Text
        variant="small"
        weight="medium"
        tone="muted"
        className="px-2 pt-1 pb-1"
      >
        Your own experts
      </Text>
      <ul className="flex flex-col">
        {experts.map((expert) => (
          <li key={expert.id}>
            <button
              type="button"
              onClick={() => onPick(expert.id)}
              className="flex min-h-11 w-full items-center gap-3 rounded-md px-2 py-1.5 text-left hover:bg-surface-hover focus-visible:bg-surface-hover focus-visible:outline-none"
            >
              <ChatFace expert={expert} size={32} />
              <span className="flex min-w-0 flex-1 flex-col">
                <Text
                  as="span"
                  variant="body"
                  weight="medium"
                  className="truncate"
                >
                  {expert.name}
                </Text>
                <Text
                  as="span"
                  variant="small"
                  tone="muted"
                  className="truncate"
                >
                  {getExpertTitle(expert.jobTitle, expert.role)}
                </Text>
              </span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );

  if (isLarge) {
    return (
      <Popover open={isOpen} onOpenChange={setIsOpen}>
        <PopoverTrigger asChild>{children}</PopoverTrigger>
        <PopoverContent
          align="start"
          aria-label="Start a chat with"
          className="max-h-96 overflow-y-auto p-1"
        >
          {list}
        </PopoverContent>
      </Popover>
    );
  }
  return (
    <Dialog
      title="Start a chat with"
      variant="compact"
      controlled={{ isOpen, set: setIsOpen }}
    >
      <Dialog.Trigger>{children}</Dialog.Trigger>
      <Dialog.Content>{list}</Dialog.Content>
    </Dialog>
  );
}
