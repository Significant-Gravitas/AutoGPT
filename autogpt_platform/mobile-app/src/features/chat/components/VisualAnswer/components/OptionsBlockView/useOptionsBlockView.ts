import { useState } from "react";

import { EVENTS } from "@/lib/analytics/rules";
import { track } from "@/lib/analytics/client";

interface Args {
  replyText: string | null;
  isBusy: boolean;
  onSend: (text: string) => boolean;
}

export function useOptionsBlockView({ replyText, isBusy, onSend }: Args) {
  // The option that went out, so the cards settle before the reply row lands.
  const [sentTitle, setSentTitle] = useState<string | null>(null);
  // Any reply settles the cards, as on the web: an option or anything typed.
  const isSettled = sentTitle !== null || replyText !== null;
  const chosen = sentTitle ?? replyText?.trim() ?? null;

  function choose(title: string) {
    if (isSettled || isBusy) return;
    if (!onSend(title)) return;
    setSentTitle(title);
    track(EVENTS.visualOptionClicked);
  }

  return { isDisabled: isSettled || isBusy, chosen, choose };
}
