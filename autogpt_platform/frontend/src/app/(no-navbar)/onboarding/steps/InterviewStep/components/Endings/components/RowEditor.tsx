"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import type { FocusEvent, KeyboardEvent, MouseEvent } from "react";

interface Props {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  onKeyDown: (
    event: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) => void;
  // Focus left the editor: the field and its buttons.
  onBlur: () => void;
  onSave: () => void;
  onCancel: () => void;
}

// Keeps the field focused through a press of Save or Cancel: Safari focuses
// no button on a click, so the field's blur would go nowhere and end the edit
// before the press lands.
function keepFieldFocused(event: MouseEvent<HTMLButtonElement>) {
  event.preventDefault();
}

// A profile row being put right: the field, at a size iPhones do not zoom
// in on, with Save and Cancel under it. Tab moves within it to Save and
// Cancel; the edit ends once focus leaves all three.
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
  function handleBlur(event: FocusEvent<HTMLDivElement>) {
    if (event.currentTarget.contains(event.relatedTarget)) return;
    onBlur();
  }

  return (
    <div className="flex w-full flex-col gap-2" onBlur={handleBlur}>
      <Input
        id={id}
        label={label}
        hideLabel
        size="small"
        textSize="body-lg"
        // The field's own bottom margin keeps room for an error line this
        // editor never shows: only the editor's gap sits above the buttons.
        wrapperClassName="mb-0"
        value={value}
        autoFocus
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={onKeyDown}
      />
      <div className="flex items-center gap-1">
        <Button
          variant="primary"
          size="row"
          onMouseDown={keepFieldFocused}
          onClick={onSave}
        >
          Save
        </Button>
        <Button
          variant="ghost"
          size="row"
          onMouseDown={keepFieldFocused}
          onClick={onCancel}
        >
          Cancel
        </Button>
      </div>
    </div>
  );
}
