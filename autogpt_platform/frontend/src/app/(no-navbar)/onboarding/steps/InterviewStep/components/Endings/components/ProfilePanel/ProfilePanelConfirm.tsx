"use client";

import { Button } from "@/components/atoms/Button/Button";
import type { ReactNode } from "react";
import {
  type ProfileConfirm,
  type ProfileRow,
  profileEditsOf,
  rowActionId,
} from "../../helpers";
import { useEditableRows } from "../../useEditableRows";
import { RowEditor } from "../RowEditor";
import { UpdatedMark } from "../UpdatedMark";
import { PanelFrame } from "./components/PanelFrame";
import { SlotRow } from "./components/SlotRow";

interface Props {
  slots: ProfileRow[];
  // What Otto heard, when the slots shown are the ones the person confirmed
  // since.
  heard?: ProfileRow[];
  isLeaving: boolean;
  onConfirm: ProfileConfirm;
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
  const {
    edited,
    editing,
    change,
    edit,
    save,
    cancel,
    isUpdated,
    handleKeyDown,
    stopEditing,
  } = useEditableRows(slots);
  return (
    <PanelFrame
      title="Is this you?"
      isTitleProminent
      footer={
        <div className="flex flex-col items-center gap-2 pt-1">
          <Button
            variant="primary"
            size="large"
            className="w-full"
            loading={isLeaving}
            disabled={isLeaving}
            onClick={() =>
              onConfirm(profileEditsOf({ heard, shown: slots, edited }), true)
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
          mark={isUpdated(index) ? <UpdatedMark /> : null}
          extra={slot.key === "tools" ? detectedTools : null}
          field={
            editing === index ? (
              <RowEditor
                id={`profile-${slot.key}`}
                label={slot.label}
                value={slot.value}
                onChange={(value) => change(index, value)}
                onKeyDown={(event) => handleKeyDown(index, event)}
                onBlur={stopEditing}
                onSave={() => save(index)}
                onCancel={() => cancel(index)}
              />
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
