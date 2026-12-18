import { router } from "expo-router";

import { releaseHeldPrompt } from "@/features/promptLink/heldPrompt";

import { clearHomeDraft, setHomeDraft, type HomeDraft } from "./homeDraft";

const OTTO = "otto";

/**
 * Opens Home with a recipient picked: an expert's ID, or null for Otto. `at`
 * makes every call a new request, so Home re-picks even when the recipient is
 * the same as last time and the user has changed it on Home since. A draft
 * goes into the composer, ready to finish and send.
 */
export function openHome(expertID: string | null, draft?: HomeDraft) {
  releaseHeldPrompt();
  const at = String(Date.now());
  if (draft) setHomeDraft(at, draft);
  else clearHomeDraft();
  router.navigate({
    pathname: "/",
    params: { recipient: expertID ?? OTTO, at },
  });
}

/** The expert ID a Home link asks for, or null for Otto. */
export function recipientFromParam(value: string | string[] | undefined) {
  const recipient = Array.isArray(value) ? value[0] : value;
  return recipient && recipient !== OTTO ? recipient : null;
}
