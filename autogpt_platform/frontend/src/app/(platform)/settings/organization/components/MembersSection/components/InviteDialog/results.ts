import type { SentInvitation } from "../../invitationLink";

export type Outcome =
  | { kind: "sent"; sent: SentInvitation }
  | { kind: "failed"; reason: string }
  | { kind: "no-seat"; reason: string }
  | { kind: "not-needed"; reason: string }
  // `isForAll`: the organization can send no more now, whoever it is to.
  | { kind: "refused"; reason: string; isForAll?: boolean };

export interface Result {
  email: string;
  outcome: Outcome;
}

export function resultTitle(results: Result[]) {
  const sent = results.filter(({ outcome }) => outcome.kind === "sent").length;
  const notNeeded = results.filter(
    ({ outcome }) => outcome.kind === "not-needed",
  ).length;
  const notSent = results.length - sent - notNeeded;
  if (sent === 0) return "None were sent";
  if (notSent > 0) return `${sent} sent, ${notSent} not sent`;
  return sent === 1 ? "Invitation sent" : `${sent} invitations sent`;
}

// The one invitation that was made, when its email didn't go.
export function onlyNotEmailed(results: Result[]) {
  if (results.length !== 1) return null;
  const [{ outcome }] = results;
  return outcome.kind === "sent" && !outcome.sent.isEmailed
    ? outcome.sent
    : null;
}
