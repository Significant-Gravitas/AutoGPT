import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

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
