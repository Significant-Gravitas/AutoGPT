"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import type { FormEvent, ReactNode } from "react";

interface Props {
  title: string;
  maxWidth: string;
  children: ReactNode;
  error?: string | null;
  /** The way out that changes nothing. */
  keepLabel: string;
  /** What that button does, when it isn't to close. */
  onKeep?: () => void;
  actionLabel: string;
  isDestructive?: boolean;
  isOff?: boolean;
  isSending: boolean;
  /** Only its buttons close it, as something would be lost with it. */
  isHeld?: boolean;
  /** A quiet way to another question, apart from the two buttons. */
  aside?: ReactNode;
  onAction: () => void;
  onClose: () => void;
}

/** A question for staff with one way out and one action. It stays open until
 * the action's answer is there. */
export function StaffDialog({
  title,
  maxWidth,
  children,
  error,
  keepLabel,
  onKeep,
  actionLabel,
  isDestructive = false,
  isOff = false,
  isSending,
  isHeld = false,
  aside,
  onAction,
  onClose,
}: Props) {
  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!isOff && !isSending) onAction();
  }

  function handleOpenChange(open: boolean) {
    if (!open && !isSending && !isHeld) onClose();
  }

  return (
    <Dialog
      title={title}
      styling={{ maxWidth }}
      // Leaves out the ✕ too.
      forceOpen={isHeld}
      controlled={{ isOpen: true, set: handleOpenChange }}
    >
      <Dialog.Content>
        <form
          onSubmit={handleSubmit}
          // Keeps the customer's address out of what clicks and replays record.
          className="ph-no-capture flex flex-col gap-4 px-1 pb-1"
        >
          {children}
          {/* Stays in view at the foot of a dialog that scrolls. */}
          <div className="sticky bottom-0 z-raised -mx-1 flex flex-col bg-surface px-1">
            {error ? (
              <Alert variant="error">
                <AlertDescription className="break-words">
                  {error}
                </AlertDescription>
              </Alert>
            ) : null}
            <Dialog.Footer className="max-lg:flex-col-reverse max-lg:items-stretch">
              {aside ? <div className="flex lg:mr-auto">{aside}</div> : null}
              <Button
                type="button"
                variant="secondary"
                size="small"
                disabled={isSending}
                onClick={onKeep ?? onClose}
              >
                {keepLabel}
              </Button>
              <Button
                type="submit"
                variant={isDestructive ? "destructive" : "primary"}
                size="small"
                loading={isSending}
                disabled={isOff}
              >
                {actionLabel}
              </Button>
            </Dialog.Footer>
          </div>
        </form>
      </Dialog.Content>
    </Dialog>
  );
}
