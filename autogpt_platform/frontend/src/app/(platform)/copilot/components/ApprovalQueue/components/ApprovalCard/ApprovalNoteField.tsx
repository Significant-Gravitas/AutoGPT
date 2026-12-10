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
  onClose: () => void;
}

export function ApprovalNoteField({
  id,
  reader,
  value,
  disabled,
  onChange,
  onClose,
}: Props) {
  // Enter answers nothing: Approve and Reject both carry the note, so the
  // person picks one. Escape on an empty note puts the link back.
  function handleKeyDown(
    e: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) {
    if (isKey(e, "Enter")) {
      e.preventDefault();
      return;
    }
    if (isKey(e, "Escape") && !value) {
      e.preventDefault();
      onClose();
    }
  }

  return (
    <Input
      id={id}
      type="text"
      size="small"
      label={`Note for ${reader}`}
      hideLabel
      placeholder={`Note for ${reader}: why, or what to do instead`}
      wrapperClassName="mb-0"
      maxLength={MAX_NOTE_LENGTH}
      autoFocus
      disabled={disabled}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      onKeyDown={handleKeyDown}
    />
  );
}
