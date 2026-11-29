import { isKey } from "@/lib/keyboard";
import { type KeyboardEvent, useState } from "react";
import type { ProfileRow } from "./helpers";

// A profile's rows as the person puts them right, one at a time: Enter keeps
// a change and Escape puts the row back as it was.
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

  function handleKeyDown(
    index: number,
    event: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>,
  ) {
    if (isKey(event, "Enter")) {
      event.preventDefault();
      setEditing(null);
      return;
    }
    if (isKey(event, "Escape")) {
      event.preventDefault();
      if (before !== null) change(index, before);
      setEditing(null);
    }
  }

  return {
    edited,
    editing,
    change,
    edit,
    handleKeyDown,
    stopEditing: () => setEditing(null),
  };
}
