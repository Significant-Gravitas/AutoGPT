"use client";

import type { KeyboardEvent } from "react";
import { Input } from "@/components/atoms/Input/Input";
import { isKey } from "@/lib/keyboard";
import { MAX_NOTE_LENGTH } from "../../helpers";

interface Props {
  id: string;
  reader: string;
  value: string;
  disabled: boolean;
  onChange: (text: string) => void;
}

export function ApprovalNoteField({
  id,
  reader,
  value,
  disabled,
  onChange,
}: Props) {
  // Enter answers nothing: Approve and Reject both carry the note, so the
  // person picks one.
  function handleKeyDown(
    e: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) {
    if (isKey(e, "Enter")) e.preventDefault();
  }

  return (
    <Input
      id={id}
      type="text"
      size="small"
      label={`Note for ${reader}`}
      hideLabel
      placeholder={`Note for ${reader} (optional)`}
      wrapperClassName="mb-0"
      maxLength={MAX_NOTE_LENGTH}
      disabled={disabled}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      onKeyDown={handleKeyDown}
    />
  );
}
