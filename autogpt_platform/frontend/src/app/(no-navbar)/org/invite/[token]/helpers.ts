import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

// An invitation's token is a UUID. Anything else never reaches the backend.
export const TOKEN_PATTERN = /^[A-Za-z0-9-]{16,64}$/;

export type InviteView =
  | "invalid"
  | "loading"
  | "signed-out"
  | "ready"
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
  hasDeclined: boolean;
}

export function resolveView({
  hasToken,
  isUserLoading,
  isSignedIn,
  details,
  detailsError,
  hasDeclined,
}: ViewArgs): InviteView {
  if (!hasToken) return "invalid";
  if (isUserLoading) return "loading";
  if (!isSignedIn) return "signed-out";
  if (hasDeclined) return "declined";
  if (detailsError) return viewForError(detailsError);
  if (!details) return "loading";
  if (details.is_member) return "member";
  if (details.status === "expired") return "expired";
  if (details.status === "revoked") return "revoked";
  if (details.status === "accepted") return "used";
  if (!details.email_matches) return "wrong-account";
  return "ready";
}

function viewForError(error: unknown): InviteView {
  if (!(error instanceof ApiError)) return "error";
  if (error.status === 404) return "not-found";
  if (error.status === 403) return "closed";
  return "error";
}

function invitePath(token: string) {
  return `/org/invite/${token}`;
}

export function getLoginRedirect(token: string) {
  return `/login?next=${encodeURIComponent(invitePath(token))}`;
}

export function getSignupRedirect(token: string) {
  return `/signup?next=${encodeURIComponent(invitePath(token))}`;
}

export function roleDescription(details: {
  is_admin: boolean;
  is_billing_manager: boolean;
}) {
  if (details.is_admin && details.is_billing_manager) {
    return "an admin and billing manager";
  }
  if (details.is_admin) return "an admin";
  if (details.is_billing_manager) return "a billing manager";
  return "a member";
}

export function errorDetail(error: unknown) {
  if (error instanceof ApiError && error.message) return error.message;
  return "Something went wrong. Please try again.";
}
