import { isKey } from "@/lib/keyboard";
import { type KeyboardEvent, useState } from "react";
import { flushSync } from "react-dom";
import { type ProfileRow, rowActionId } from "./helpers";

// A profile's rows as the person puts them right, one at a time: Save or
// Enter keeps a change, and Cancel or Escape puts the row back as it was.
// Each hands focus back to the row's own button.
export function useEditableRows(rows: ProfileRow[]) {
  const [edited, setEdited] = useState(rows);
  const [editing, setEditing] = useState<number | null>(null);
  // The row's value as it was when this edit began, for Escape.
  const [before, setBefore] = useState<string | null>(null);

  function change(index: number, value: string) {
    setEdited((current) =>
      current.map((row, at) => (at === index ? { ...row, value } : row)),
    );
  }

  function edit(index: number) {
    setBefore(edited[index]?.value ?? null);
    setEditing(index);
  }

  // The row's button is back on screen once the edit ends, and takes focus.
  function finishEditing(index: number) {
    flushSync(() => setEditing(null));
    const key = edited[index]?.key;
    if (key) document.getElementById(rowActionId(key))?.focus();
  }

  function save(index: number) {
    finishEditing(index);
  }

  function cancel(index: number) {
    if (before !== null) change(index, before);
    finishEditing(index);
  }

  function handleKeyDown(
    index: number,
    event: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) {
    if (isKey(event, "Enter")) {
      event.preventDefault();
      save(index);
      return;
    }
    if (isKey(event, "Escape")) {
      event.preventDefault();
      cancel(index);
    }
  }

  // The row differs from what the card opened with, and is not being edited.
  function isUpdated(index: number) {
    return (
      editing !== index &&
      (edited[index]?.value ?? "").trim() !== (rows[index]?.value ?? "").trim()
    );
  }

  return {
    edited,
    editing,
    change,
    edit,
    save,
    cancel,
    isUpdated,
    handleKeyDown,
    stopEditing: () => setEditing(null),
  };
}
