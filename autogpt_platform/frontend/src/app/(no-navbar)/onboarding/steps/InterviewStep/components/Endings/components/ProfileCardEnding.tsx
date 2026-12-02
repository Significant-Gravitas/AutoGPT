"use client";

import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  type ProfileEdits,
  type ProfileRow,
  profileEditsOf,
  rowActionId,
} from "../helpers";
import { useEditableRows } from "../useEditableRows";
import { RowEditor } from "./RowEditor";
import { UpdatedMark } from "./UpdatedMark";
import { StickyFooter } from "./StickyFooter";

interface Props {
  rows: ProfileRow[];
  // What Otto heard, when the rows shown are the ones the person confirmed
  // since.
  heard?: ProfileRow[];
  isLeaving?: boolean;
  onConfirm?: (edits: ProfileEdits | null) => void;
}

// The person as the interview heard them; each row can be put right.
export function ProfileCardEnding({
  rows,
  heard = rows,
  isLeaving = false,
  onConfirm,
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
  } = useEditableRows(rows);

  return (
    <section
      aria-label="Your profile"
      className={cn(
        HIDDEN_FROM_REPLAY,
        "flex w-full max-w-md flex-col gap-3 rounded-large border border-border-base bg-surface p-5",
      )}
    >
      <Text variant="body" weight="medium" tone="muted">
        Is this you?
      </Text>
      <dl className="flex flex-col gap-3">
        {edited.map((row, index) => (
          <div key={row.key} className="flex flex-col gap-1">
            <dt className="flex items-center gap-2">
              <Text variant="small" tone="muted">
                {row.label}
              </Text>
              {isUpdated(index) && <UpdatedMark />}
            </dt>
            <dd className="flex items-start justify-between gap-2">
              {editing === index ? (
                <RowEditor
                  id={`profile-${row.key}`}
                  label={row.label}
                  value={row.value}
                  onChange={(value) => change(index, value)}
                  onKeyDown={(event) => handleKeyDown(index, event)}
                  onBlur={stopEditing}
                  onSave={() => save(index)}
                  onCancel={() => cancel(index)}
                />
              ) : (
                <Text variant="body" weight="medium">
                  {row.value}
                </Text>
              )}
              {editing !== index && (
                <Button
                  id={rowActionId(row.key)}
                  variant="ghost"
                  size="small"
                  aria-label={`Edit ${row.label.toLowerCase()}`}
                  disabled={isLeaving}
                  onClick={() => edit(index)}
                >
                  Edit
                </Button>
              )}
            </dd>
          </div>
        ))}
      </dl>
      {onConfirm && (
        <StickyFooter corner="large">
          <Button
            variant="primary"
            size="large"
            className="w-full"
            loading={isLeaving}
            disabled={isLeaving}
            onClick={() =>
              onConfirm(profileEditsOf({ heard, shown: rows, edited }))
            }
          >
            That&apos;s me
          </Button>
        </StickyFooter>
      )}
    </section>
  );
}
