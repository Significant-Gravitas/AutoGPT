import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { invitePath } from "@/services/org-team/invitation-link";

// An invitation's token is a UUID. This looser shape keeps anything far off it
// from ever reaching the backend.
export const TOKEN_PATTERN = /^[A-Za-z0-9-]{16,64}$/;

export type InviteView =
  | "invalid"
  | "loading"
  | "signed-out"
  | "ready"
  | "step-first"
  | "joined"
  | "wrong-account"
  | "member"
  | "expired"
  | "revoked"
  | "used"
  | "not-found"
  | "closed"
  | "declined"
  | "error";

interface ViewArgs {
  hasToken: boolean;
  isUserLoading: boolean;
  isSignedIn: boolean;
  details: InvitationDetailsResponse | undefined;
  detailsError: unknown;
  isAddressUnproven: boolean;
  hasJoined: boolean;
  hasDeclined: boolean;
}

export function resolveView({
  hasToken,
  isUserLoading,
  isSignedIn,
  details,
  detailsError,
  isAddressUnproven,
  hasJoined,
  hasDeclined,
}: ViewArgs): InviteView {
  if (!hasToken) return "invalid";
  if (isUserLoading) return "loading";
  if (!isSignedIn) return "signed-out";
  if (hasJoined) return "joined";
  if (hasDeclined) return "declined";
  if (detailsError) return viewForError(detailsError);
  if (!details) return "loading";
  if (details.is_member) return "member";
  if (!details.email_matches) return "wrong-account";
  if (details.status === "expired") return "expired";
  if (details.status === "revoked") return "revoked";
  if (details.status === "accepted") return "used";
  return hasRole(details) && isAddressUnproven ? "step-first" : "ready";
}

export function hasRole(details: InvitationDetailsResponse) {
  return Boolean(details.is_admin || details.is_billing_manager);
}

function viewForError(error: unknown): InviteView {
  if (!(error instanceof ApiError)) return "error";
  if (error.status === 404) return "not-found";
  if (error.status === 403) return "closed";
  return "error";
}

export function getLoginRedirect(token: string) {
  return `/login?next=${encodeURIComponent(invitePath(token))}`;
}
