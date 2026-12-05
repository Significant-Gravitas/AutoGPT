// The backend's EMAIL_NOT_VERIFIED_DETAIL (backend/data/user.py), which its
// error handler answers as the detail of a 428. One sentence for every
// refused action, so this match stays a match.
const EMAIL_NOT_VERIFIED_DETAIL = "Verify your email address to continue.";

export const VERIFY_EMAIL_TO_CONTINUE = EMAIL_NOT_VERIFIED_DETAIL;

export function isVerifiedEmailRequiredResponse(status: number, body: unknown) {
  if (status !== 428 || typeof body !== "object" || body === null) return false;
  return (body as { detail?: unknown }).detail === EMAIL_NOT_VERIFIED_DETAIL;
}

export function isVerifiedEmailRequiredError(error: unknown) {
  if (typeof error !== "object" || error === null) return false;
  const { status, response } = error as {
    status?: unknown;
    response?: unknown;
  };
  return (
    typeof status === "number" &&
    isVerifiedEmailRequiredResponse(status, response)
  );
}
