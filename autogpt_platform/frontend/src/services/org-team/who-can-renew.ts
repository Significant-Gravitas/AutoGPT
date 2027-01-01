import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

const ROLES = {
  owner: { name: "Owner", inASentence: "owner" },
  both: { name: "Admin & billing", inASentence: "billing manager" },
  billing: { name: "Billing manager", inASentence: "billing manager" },
  admin: { name: "Admin", inASentence: "admin" },
};

/** What somebody who can renew the plan is called: in a list, and within a
 *  sentence or after their name. */
export function renewerRole(member: OrgMemberResponse) {
  if (member.is_owner) return ROLES.owner;
  if (!member.is_billing_manager) return ROLES.admin;
  return member.is_admin ? ROLES.both : ROLES.billing;
}

// The owner, then the billing managers, then the other admins.
export function whoCanRenew(members: OrgMemberResponse[]) {
  return [
    ...members.filter((member) => member.is_owner),
    ...members.filter(
      (member) => member.is_billing_manager && !member.is_owner,
    ),
    ...members.filter(
      (member) =>
        member.is_admin && !member.is_billing_manager && !member.is_owner,
    ),
  ];
}
