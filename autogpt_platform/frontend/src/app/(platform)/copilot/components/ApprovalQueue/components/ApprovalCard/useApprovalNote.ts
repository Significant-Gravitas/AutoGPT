import { useState } from "react";

// The optional note sent with the card's answer. Closed, it sends nothing.
export function useApprovalNote() {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");

  function close() {
    setOpen(false);
    setText("");
  }

  return {
    open,
    text,
    setText,
    show: () => setOpen(true),
    close,
    value: open ? text.trim() || undefined : undefined,
  };
}
