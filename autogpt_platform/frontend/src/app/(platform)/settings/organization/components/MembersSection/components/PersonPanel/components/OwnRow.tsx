import { CreditCardIcon } from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Text } from "@/components/atoms/Text/Text";

import { flagsToRole } from "../../../../OrgRoleSelect/roleAccess";
import { ActionRow } from "../../ActionRow";
import { ownRole } from "../helpers";

interface Props {
  orgName: string;
  member: OrgMemberResponse;
  ownerName: string;
  hasBilling: boolean;
}

export function OwnRow({ orgName, member, ownerName, hasBilling }: Props) {
  const role = ownRole(flagsToRole(member), orgName);
  return (
    <>
      <div className="flex flex-col border-t border-separator pt-4">
        <Text variant="body" weight="medium">
          {member.is_owner ? `You own ${orgName}` : role.title}
        </Text>
        {member.is_owner ? null : (
          <Text variant="small" tone="muted">
            {role.detail} Only {ownerName} can change your role.
          </Text>
        )}
      </div>
      {member.is_billing_manager && !member.is_owner && hasBilling ? (
        <ActionRow
          icon={CreditCardIcon}
          title="Open billing"
          href="/settings/billing"
        />
      ) : null}
    </>
  );
}
