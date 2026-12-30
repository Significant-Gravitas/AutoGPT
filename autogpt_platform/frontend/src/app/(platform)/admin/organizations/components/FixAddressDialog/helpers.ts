import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";

const ALREADY_WAITING = "A setup for this address is already waiting";

/** The old setup is gone and the new one isn't there, or may not be: *refusal*
 * is the server's sentence, or empty when no answer came. */
export function describeLost(oldAddress: string, refusal: string) {
  const canceled = `The setup for ${oldAddress} is canceled`;
  if (!refusal) {
    return `${canceled}. No answer came for the new one, so it isn't known whether it was saved. Try again: if it was, that is refused and nothing is saved twice.`;
  }
  // Saved after all by a press whose answer never came.
  if (refusal.startsWith(ALREADY_WAITING)) return `${canceled}. ${refusal}`;
  const sentence = /[.!?]$/.test(refusal) ? refusal : `${refusal}.`;
  return `${canceled}, but the new one wasn't saved: ${sentence} Nothing waits for either address now.`;
}

export function hasEnded(setup: PendingCustomerSetup) {
  return setup.ends_at !== null && setup.ends_at <= new Date();
}
