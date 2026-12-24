import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

import { flagsToRole } from "../OrgRoleSelect/roleAccess";

interface Viewer {
  isSelf: boolean;
  isAdmin: boolean;
  isOwner: boolean;
}

// What the viewer may do to a member. Only the owner hands out or takes away
// admin and billing manager, or removes someone who holds one (the backend's
// orgs/roles.py); admins remove plain members.
export function memberActions(
  member: OrgMemberResponse,
  { isSelf, isAdmin, isOwner }: Viewer,
) {
  const isManaged = isAdmin && !member.is_owner && !isSelf;
  return {
    canRemove: isManaged && (isOwner || flagsToRole(member) === "member"),
    canChangeRole: isManaged && isOwner,
  };
}
