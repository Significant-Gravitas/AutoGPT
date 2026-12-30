export interface InvitedRole {
  is_admin: boolean | null;
  is_billing_manager: boolean | null;
}

/** What the invitation makes the person, with its article. */
export function invitedRole({ is_admin, is_billing_manager }: InvitedRole) {
  if (is_admin && is_billing_manager) return "an admin and billing manager";
  if (is_admin) return "an admin";
  if (is_billing_manager) return "a billing manager";
  return "a member";
}

/** An invitation's last day: "Mon, Dec 28", which stays on one line. */
export function formatInvitationDay(day: Date | string) {
  return new Date(day)
    .toLocaleDateString("en-US", {
      weekday: "short",
      month: "short",
      day: "numeric",
    })
    .replaceAll(" ", "\u00a0");
}

/** The second line of an invitation's row: "As a member · until Mon, Dec 28". */
export function invitationRowDetail(
  invitation: InvitedRole & { expires_at: Date | string },
) {
  return `As ${invitedRole(invitation)} · until\u00a0${formatInvitationDay(invitation.expires_at)}`;
}

/** What joining means for the person, by the role they are invited to. */
export function joiningMeans(orgName: string, role: InvitedRole) {
  return `You'll work there with ${workThere(orgName, role)}. ${orgName} pays for the work you do.`;
}

function workThere(
  orgName: string,
  { is_admin, is_billing_manager }: InvitedRole,
) {
  if (is_admin && is_billing_manager) {
    return `Otto, and manage ${orgName}'s people, teams, plan and spend`;
  }
  if (is_admin) return `Otto, and manage ${orgName}'s people and teams`;
  if (is_billing_manager) return `Otto, and see ${orgName}'s plan and spend`;
  return `Otto and the workflows ${orgName} has built`;
}

const LONGEST_NAME_ON_A_BUTTON = 24;

/** "Join Acme", or "Join" when the name is too long for a button. */
export function buttonWithName(verb: string, name: string, short = verb) {
  return [...name].length > LONGEST_NAME_ON_A_BUTTON
    ? short
    : `${verb} ${name}`;
}
