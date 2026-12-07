"use client";

import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { isKey } from "@/lib/keyboard";

interface Props {
  title: string | null;
  isSaving: boolean;
  onSubmit: (title: string) => void;
  onCancel: () => void;
}

/** Mounted only while renaming, so the field always starts from the chat's
 *  current name. */
export function RenameChatDialog({
  title,
  isSaving,
  onSubmit,
  onCancel,
}: Props) {
  const [value, setValue] = useState(title ?? "");

  return (
    <Dialog
      title="Rename chat"
      styling={{ maxWidth: "30rem", minWidth: "auto" }}
      controlled={{
        isOpen: true,
        set: async (open) => {
          if (!open && !isSaving) onCancel();
        },
      }}
    >
      <Dialog.Content>
        <Input
          id="rename-chat-title"
          label="Chat name"
          hideLabel
          autoFocus
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={(event) => {
            if (isKey(event, "Enter")) {
              event.preventDefault();
              onSubmit(value);
            }
          }}
        />
        <Dialog.Footer>
          <Button variant="secondary" onClick={onCancel} disabled={isSaving}>
            Cancel
          </Button>
          <Button
            onClick={() => onSubmit(value)}
            loading={isSaving}
            disabled={!value.trim()}
          >
            Save
          </Button>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
