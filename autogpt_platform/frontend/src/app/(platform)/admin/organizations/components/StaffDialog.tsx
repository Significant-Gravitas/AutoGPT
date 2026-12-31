"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import type { FormEvent, ReactNode } from "react";
import { useShowEnd } from "../useShowEnd";

interface Props {
  title: string;
  maxWidth: string;
  children: ReactNode;
  error?: string | null;
  /** Names what is asked at the end of the dialog now, to show that part. */
  question?: string | null;
  /** The way out that changes nothing. */
  keepLabel: string;
  /** What that button does, when it isn't to close. */
  onKeep?: () => void;
  /** Left out when there is nothing to do but close it. */
  actionLabel?: string;
  isDestructive?: boolean;
  isOff?: boolean;
  isSending: boolean;
  /** What has to be filled in before the action, always in view above it. */
  needed?: ReactNode;
  /** A quiet way to another question, apart from the two buttons. */
  aside?: ReactNode;
  onAction?: () => void;
  onClose: () => void;
}

/** A question for staff with one way out and one action. It stays open until
 * the action's answer is there. */
export function StaffDialog({
  title,
  maxWidth,
  children,
  error,
  question,
  keepLabel,
  onKeep,
  actionLabel,
  isDestructive = false,
  isOff = false,
  isSending,
  needed,
  aside,
  onAction,
  onClose,
}: Props) {
  const formRef = useShowEnd<HTMLFormElement>(error, question);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!isOff && !isSending) onAction?.();
  }

  function handleOpenChange(open: boolean) {
    if (!open && !isSending) onClose();
  }

  return (
    <Dialog
      title={title}
      styling={{ maxWidth }}
      controlled={{ isOpen: true, set: handleOpenChange }}
    >
      <Dialog.Content>
        <form
          ref={formRef}
          onSubmit={handleSubmit}
          // Keeps the customer's address out of what clicks and replays record.
          className="ph-no-capture flex flex-col gap-4 px-1 pb-1"
        >
          {children}
          {/* Stays in view at the foot of a dialog that scrolls. */}
          <div className="sticky -bottom-1 z-raised -mx-1 -mb-1 flex flex-col bg-surface px-1 pb-1">
            {needed ? <div className="pt-3 pb-4">{needed}</div> : null}
            {error ? (
              <Alert variant="error">
                <AlertDescription className="break-words">
                  {error}
                </AlertDescription>
              </Alert>
            ) : null}
            <Dialog.Footer className="max-lg:flex-col-reverse max-lg:items-stretch">
              {aside ? (
                <div className="flex max-lg:flex-col lg:mr-auto">{aside}</div>
              ) : null}
              <Button
                type="button"
                variant="secondary"
                size="small"
                disabled={isSending}
                onClick={onKeep ?? onClose}
              >
                {keepLabel}
              </Button>
              {actionLabel ? (
                <Button
                  type="submit"
                  variant={isDestructive ? "destructive" : "primary"}
                  size="small"
                  loading={isSending}
                  disabled={isOff}
                >
                  {actionLabel}
                </Button>
              ) : null}
            </Dialog.Footer>
          </div>
        </form>
      </Dialog.Content>
    </Dialog>
  );
}
