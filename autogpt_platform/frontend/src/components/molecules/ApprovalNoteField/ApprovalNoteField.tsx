"use client";

import { type KeyboardEvent, useId } from "react";
import { Input } from "@/components/atoms/Input/Input";
import { isKey } from "@/lib/keyboard";
import { MAX_NOTE_LENGTH } from "./helpers";

interface Props {
  // Who reads it: Otto or the Expert. A workflow's own step names no one.
  reader?: string | null;
  value: string;
  disabled: boolean;
  onChange: (text: string) => void;
}

export function ApprovalNoteField({
  reader = null,
  value,
  disabled,
  onChange,
}: Props) {
  // The same card can be open twice, in the chat and in its review dialog.
  const id = useId();
  const label = reader ? `Note for ${reader}` : "Note";

  // Enter answers nothing: both answers carry the note, so the person picks one.
  function handleKeyDown(
    e: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) {
    if (isKey(e, "Enter")) e.preventDefault();
  }

  return (
    <div data-slot="approval-note-field">
      <Input
        id={id}
        type="text"
        size="small"
        label={label}
        hideLabel
        placeholder={`${label} (optional)`}
        wrapperClassName="mb-0"
        maxLength={MAX_NOTE_LENGTH}
        disabled={disabled}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
      />
    </div>
  );
}
