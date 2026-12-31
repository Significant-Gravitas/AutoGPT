import type { InvitationCreateResponse } from "@/app/api/__generated__/models/invitationCreateResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { formatOpenUntil } from "@/services/org-team/invitation-words";

// What sending an invitation gives back. The link is kept only while its
// dialog is open: it lets its holder answer for the address.
export interface SentInvitation {
  email: string;
  link: string;
  until: string;
  isEmailed: boolean;
}

export function sentInvitation(
  response: InvitationCreateResponse,
): SentInvitation {
  return {
    email: response.email,
    // As the email carries it. A server that doesn't know its frontend's
    // address sends no email and no link, so this app's own address stands in.
    link:
      response.join_url ??
      `${window.location.origin}/org/invite/${response.token}`,
    until: formatOpenUntil(response.expires_at),
    isEmailed: response.email_sent ?? false,
  };
}

// Each says whether the link went anywhere, for a caller that hasn't shown it.
export async function copyLink(link: string) {
  try {
    await navigator.clipboard.writeText(link);
    toast({ title: "Invitation link copied", variant: "success" });
    return true;
  } catch {
    toast({
      title: "Couldn't copy the link",
      description: "Select the link and copy it by hand.",
      variant: "destructive",
    });
    return false;
  }
}

export async function shareLink(sent: SentInvitation, orgName: string) {
  try {
    await navigator.share({
      text: `Your invitation to ${orgName} on AutoGPT. It is open until ${sent.until.replaceAll("\u00a0", " ")}.`,
      url: sent.link,
    });
    return true;
  } catch (error) {
    const wasClosed = error instanceof Error && error.name === "AbortError";
    return wasClosed || copyLink(sent.link);
  }
}
