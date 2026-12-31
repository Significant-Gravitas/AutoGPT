import { Dialog } from "@/components/molecules/Dialog/Dialog";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { isComposingEvent } from "@/lib/keyboard";
import type { Org } from "@/services/org-team/store";
import { Slot } from "@radix-ui/react-slot";
import { type ReactElement, useState } from "react";
import { HirePanel } from "./HirePanel";
import type { Hiring } from "./useHiring";
import { useIsPhone } from "./useIsPhone";

interface Props {
  expertName: string;
  company: Org;
  hiring: Hiring;
  isHiring: boolean;
  /** What opens it: the arrow, or the field itself on a phone. */
  trigger: ReactElement;
}

/** The whole choice of who to hire for: a panel under its button on a computer,
 *  a drawer on a phone. */
export function HireForMenu({
  expertName,
  company,
  hiring,
  isHiring,
  trigger,
}: Props) {
  const isPhone = useIsPhone();
  const [isOpen, setIsOpen] = useState(false);

  const panel = (
    <HirePanel
      expertName={expertName}
      company={company}
      hiring={hiring}
      isHiring={isHiring}
      alwaysOpen
      onHire={async () => {
        if (await hiring.hire()) setIsOpen(false);
      }}
    />
  );

  if (isPhone) {
    return (
      <>
        <Slot
          aria-haspopup="dialog"
          aria-expanded={isOpen}
          onClick={() => setIsOpen(true)}
        >
          {trigger}
        </Slot>
        <Dialog
          title="Hire for"
          variant="compact"
          controlled={{ isOpen, set: setIsOpen }}
        >
          <Dialog.Content>{panel}</Dialog.Content>
        </Dialog>
      </>
    );
  }

  return (
    <Popover open={isOpen} onOpenChange={setIsOpen}>
      <PopoverTrigger asChild>{trigger}</PopoverTrigger>
      <PopoverContent
        align="end"
        aria-label={`Hire ${expertName} for`}
        collisionPadding={16}
        variant="menu"
        className="w-[21rem]"
        onOpenAutoFocus={(event) => {
          // The place to type, not the first chip's ✕.
          event.preventDefault();
          if (event.target instanceof HTMLElement)
            event.target.querySelector("input")?.focus();
        }}
        onEscapeKeyDown={(event) => {
          // While an IME composes, Escape drops its candidate, not the panel.
          if (isComposingEvent(event)) event.preventDefault();
        }}
      >
        <div className="p-3">{panel}</div>
      </PopoverContent>
    </Popover>
  );
}
