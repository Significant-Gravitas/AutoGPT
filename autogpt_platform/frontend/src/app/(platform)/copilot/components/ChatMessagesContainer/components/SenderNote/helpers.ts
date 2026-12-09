import { getSentFromDisplayName, type SentFrom } from "../../../../sentFrom";

// The note's header and its link: the sender by name, or, for an Expert the
// message does not name and the roster has not resolved, no name at all.
export function senderNoteText(
  sentFrom: SentFrom,
  resolvedExpertName: string | null | undefined,
) {
  const href = `/copilot?sessionId=${sentFrom.sessionId}`;
  if (sentFrom.expertId && !sentFrom.expertName && !resolvedExpertName) {
    return {
      heading: "Note from an Expert",
      openLabel: "Open their chat",
      href,
    };
  }
  const name = getSentFromDisplayName(sentFrom, resolvedExpertName);
  return {
    heading: `Note from ${name}`,
    openLabel: `Open ${name}'s chat`,
    href,
  };
}
