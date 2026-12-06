"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import type { KeyboardEvent, MouseEvent } from "react";

interface Props {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  onKeyDown: (
    event: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) => void;
  onBlur: () => void;
  onSave: () => void;
  onCancel: () => void;
}

// Keeps the field focused through a press of Save or Cancel, so its blur
// never ends the edit before the press lands.
function keepFieldFocused(event: MouseEvent<HTMLButtonElement>) {
  event.preventDefault();
}

// A profile row being put right: the field, at a size iPhones do not zoom
// in on, with Save and Cancel under it.
export function RowEditor({
  id,
  label,
  value,
  onChange,
  onKeyDown,
  onBlur,
  onSave,
  onCancel,
}: Props) {
  return (
    <div className="flex w-full flex-col gap-2">
      <Input
        id={id}
        label={label}
        hideLabel
        size="small"
        textSize="body-lg"
        value={value}
        autoFocus
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={onKeyDown}
        onBlur={onBlur}
      />
      <div className="flex items-center gap-2">
        <Button
          variant="primary"
          size="small"
          onMouseDown={keepFieldFocused}
          onClick={onSave}
        >
          Save
        </Button>
        <Button
          variant="ghost"
          size="small"
          onMouseDown={keepFieldFocused}
          onClick={onCancel}
        >
          Cancel
        </Button>
      </div>
    </div>
  );
}
