import { CreditCardIcon, Logout03Icon } from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Text } from "@/components/atoms/Text/Text";

import { flagsToRole } from "../../../../../roleAccess";
import { ASK_TO_DELETE_URL } from "../../../plan";
import { ActionRow } from "../../ActionRow";
import { InlineLink } from "../../InlineLink";
import { ownRole } from "../helpers";

interface Props {
  orgName: string;
  member: OrgMemberResponse;
  ownerName: string;
  hasBilling: boolean;
  isAlone: boolean;
  onLeave: () => void;
}

export function OwnRow({
  orgName,
  member,
  ownerName,
  hasBilling,
  isAlone,
  onLeave,
}: Props) {
  const role = flagsToRole(member);
  const own = ownRole(role, orgName);
  return (
    <>
      <div className="flex flex-col border-t border-separator pt-4">
        <Text variant="body" weight="medium">
          {member.is_owner ? `You own ${orgName}` : own.title}
        </Text>
        <Text variant="small" tone="muted">
          {member.is_owner
            ? `To hand it over, open the person who should take over.${isAlone ? " Invite someone first." : ""}`
            : `${own.detail} Only ${ownerName} can change your role.`}
        </Text>
        {member.is_owner && hasBilling ? (
          <Text variant="small" tone="muted">
            To delete {orgName},{" "}
            <InlineLink href={ASK_TO_DELETE_URL}>email AutoGPT</InlineLink>.
          </Text>
        ) : null}
      </div>
      {member.is_billing_manager && !member.is_owner && hasBilling ? (
        <ActionRow
          icon={CreditCardIcon}
          title="Open billing"
          action="/settings/billing"
        />
      ) : null}
      {member.is_owner ? null : (
        <ActionRow
          icon={Logout03Icon}
          title={`Leave ${orgName}`}
          detail={
            role === "member"
              ? "You can't leave by yourself yet. See who can remove you, and what is deleted."
              : `Only ${ownerName} can remove you, because you have a role.`
          }
          action={onLeave}
        />
      )}
    </>
  );
}
