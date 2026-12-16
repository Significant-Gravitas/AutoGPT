import { useState } from "react";

export type CreateExpertView = "basic" | "advanced" | "workflows" | "skills";

interface Args {
  open: boolean;
  userId: string | undefined;
}

// Which view the dialog shows lives above the form, because the dialog's title
// follows it. Every opening, and every change of account, starts on the first
// view; closing leaves it alone so the content does not swap on its way out.
export function useCreateExpertView({ open, userId }: Args) {
  const [view, setView] = useState<CreateExpertView>("basic");
  const [seen, setSeen] = useState({ open, userId });

  if (seen.open !== open || seen.userId !== userId) {
    setSeen({ open, userId });
    if (open) setView("basic");
  }

  return { view, setView };
}
