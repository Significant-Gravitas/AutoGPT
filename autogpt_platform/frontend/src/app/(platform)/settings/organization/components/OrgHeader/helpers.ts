import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { nameOnRecord } from "@/components/contextual/PlanContact/message";

import { flagsToRole, getRole } from "../../roleAccess";
import { firstName } from "../MembersSection/helpers";

interface Args {
  orgName: string;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse;
}

export function whoYouAre({ orgName, members, currentMember }: Args) {
  if (currentMember.is_owner)
    return members.length === 1
      ? `You own ${orgName}, and you're the only person in it.`
      : `You own ${orgName}.`;
  const { withArticle } = getRole(flagsToRole(currentMember));
  const you = `You're ${withArticle} of ${orgName}.`;
  const owner = members.find((member) => member.is_owner);
  // Without a name there is nothing to add: their row says who the owner is.
  return owner && nameOnRecord(owner.name)
    ? `${you} ${firstName(owner)} owns it.`
    : you;
}
