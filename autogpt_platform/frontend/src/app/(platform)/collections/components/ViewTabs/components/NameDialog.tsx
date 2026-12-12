"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { isKey } from "@/lib/keyboard";
import { useState } from "react";

interface Props {
  open: boolean;
  title: string;
  initial: string;
  isSaving: boolean;
  onCancel(): void;
  onSave(name: string): void;
}

export function NameDialog({
  open,
  title,
  initial,
  isSaving,
  onCancel,
  onSave,
}: Props) {
  return (
    <Dialog
      controlled={{
        isOpen: open,
        set: (next) => {
          if (!next) onCancel();
        },
      }}
      styling={{ maxWidth: "24rem" }}
      title={title}
    >
      <Dialog.Content>
        {open ? (
          <NameForm
            initial={initial}
            isSaving={isSaving}
            onCancel={onCancel}
            onSave={onSave}
          />
        ) : null}
      </Dialog.Content>
    </Dialog>
  );
}

function NameForm({
  initial,
  isSaving,
  onCancel,
  onSave,
}: Omit<Props, "open" | "title">) {
  const [name, setName] = useState(initial);
  const clean = name.trim();
  return (
    <div className="flex flex-col gap-3">
      <Input
        id="view-name"
        label="View name"
        value={name}
        maxLength={60}
        autoFocus
        onChange={(e) => setName(e.target.value)}
        onKeyDown={(e) => {
          if (isKey(e, "Enter") && clean) onSave(clean);
        }}
      />
      <div className="flex justify-end gap-2">
        <Button variant="secondary" onClick={onCancel}>
          Cancel
        </Button>
        <Button
          disabled={!clean}
          loading={isSaving}
          onClick={() => onSave(clean)}
        >
          Save
        </Button>
      </div>
    </div>
  );
}
