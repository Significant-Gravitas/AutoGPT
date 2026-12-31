const INVITE_PREFIX = "/org/invite/";

/** The page an emailed invitation opens. */
export function invitePath(token: string) {
  return `${INVITE_PREFIX}${token}`;
}

export function isInvitePath(path: string | null) {
  return path?.startsWith(INVITE_PREFIX) ?? false;
}
