"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

interface Props {
  /** The schedule about to go; null keeps the dialog closed. */
  scheduleName: string | null;
  isDeleting: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

export function DeleteScheduleDialog({
  scheduleName,
  isDeleting,
  onConfirm,
  onCancel,
}: Props) {
  return (
    <Dialog
      title="Delete schedule"
      styling={{ maxWidth: "30rem", minWidth: "auto" }}
      controlled={{
        isOpen: scheduleName !== null,
        set: async (open) => {
          if (!open && !isDeleting) onCancel();
        },
      }}
    >
      <Dialog.Content>
        <Text variant="body">
          Delete{" "}
          <Text
            variant="body"
            weight="medium"
            as="span"
            className="break-words"
          >
            &quot;{scheduleName}&quot;
          </Text>
          ? It will stop running. This cannot be undone.
        </Text>
        <Dialog.Footer>
          <Button variant="secondary" onClick={onCancel} disabled={isDeleting}>
            Cancel
          </Button>
          <Button
            variant="destructive"
            onClick={onConfirm}
            loading={isDeleting}
          >
            Delete
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
