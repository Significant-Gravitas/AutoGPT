"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import type { ReactNode } from "react";
import {
  type ProfileEdits,
  type ProfileRow,
  profileEditsOf,
  rowActionId,
} from "../../helpers";
import { useEditableRows } from "../../useEditableRows";
import { PanelFrame } from "./components/PanelFrame";
import { SlotRow } from "./components/SlotRow";

interface Props {
  slots: ProfileRow[];
  // What Otto heard, when the slots shown are the ones the person confirmed
  // since.
  heard?: ProfileRow[];
  isLeaving: boolean;
  onConfirm: (edits: ProfileEdits | null) => void;
  // A failed finish, and the way on without the edits, by the button.
  footer?: ReactNode;
  detectedTools?: ReactNode;
}

// The same panel once the interview is over: each slot can be put right or
// added to, and "That's me" goes on with the corrections.
export function ProfilePanelConfirm({
  slots,
  heard = slots,
  isLeaving,
  onConfirm,
  footer,
  detectedTools,
}: Props) {
  const { edited, editing, change, edit, handleKeyDown, stopEditing } =
    useEditableRows(slots);
  return (
    <PanelFrame
      title="Is this you?"
      footer={
        <div className="flex flex-col items-center gap-2 pt-1">
          <Button
            variant="primary"
            size="large"
            className="w-full"
            loading={isLeaving}
            disabled={isLeaving}
            onClick={() =>
              onConfirm(profileEditsOf({ heard, shown: slots, edited }))
            }
          >
            That&apos;s me
          </Button>
          {footer}
        </div>
      }
    >
      {edited.map((slot, index) => (
        <SlotRow
          key={slot.key}
          slot={slot}
          extra={slot.key === "tools" ? detectedTools : null}
          field={
            editing === index ? (
              <div className="flex w-full flex-col gap-1">
                <Input
                  id={`profile-${slot.key}`}
                  label={slot.label}
                  hideLabel
                  size="small"
                  value={slot.value}
                  autoFocus
                  onChange={(event) => change(index, event.target.value)}
                  onKeyDown={(event) => handleKeyDown(index, event)}
                  onBlur={stopEditing}
                />
                <Text variant="small" tone="muted">
                  Enter to keep · Esc to undo
                </Text>
              </div>
            ) : null
          }
          action={
            editing === index ? null : (
              <Button
                id={rowActionId(slot.key)}
                variant="link-quiet"
                size="inline-xs"
                tone="quiet"
                className="min-h-8 shrink-0"
                aria-label={`${slot.value ? "Edit" : "Add"} ${slot.label.toLowerCase()}`}
                disabled={isLeaving}
                onClick={() => edit(index)}
              >
                {slot.value ? "Edit" : "Add"}
              </Button>
            )
          }
        />
      ))}
    </PanelFrame>
  );
}
