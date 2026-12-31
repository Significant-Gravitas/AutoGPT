import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { THE_OWNER } from "@/components/contextual/PlanContact/owner-message";

import {
  ORG_ROLE_OPTIONS,
  getRole,
  type OrgRole,
} from "../../../../../roleAccess";

const DESCRIPTION_ID = "invite-role-description";

interface Props {
  role: OrgRole;
  onChange: (role: OrgRole) => void;
  isOwner: boolean;
  ownerName: string;
  disabled: boolean;
}

export function RoleField({
  role,
  onChange,
  isOwner,
  ownerName,
  disabled,
}: Props) {
  if (!isOwner) {
    const owner =
      ownerName === THE_OWNER ? THE_OWNER : `${ownerName}, the owner,`;
    return (
      <div className="flex flex-col">
        <Text variant="body" weight="medium">
          Role
        </Text>
        <Text variant="small" tone="secondary">
          They join as members. Only {owner} can invite someone with a role.
        </Text>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      <Select
        id="invite-role"
        label="Role"
        labelVariant="body"
        size="small"
        wrapperClassName="!mb-0"
        aria-describedby={DESCRIPTION_ID}
        value={role}
        onValueChange={(value) => onChange(value as OrgRole)}
        options={ORG_ROLE_OPTIONS}
        renderItem={(option) => (
          <span className="flex max-w-[min(29rem,calc(100vw-7rem))] flex-col">
            <span>{option.label}</span>
            <Text
              as="span"
              variant="small"
              tone="secondary"
              className="[[data-slot=select-value]_&]:hidden"
            >
              {getRole(option.value as OrgRole).description}
            </Text>
          </span>
        )}
        disabled={disabled}
      />
      <div id={DESCRIPTION_ID} className="flex flex-col gap-1">
        <Text
          variant="small"
          tone="muted"
          className={cn(role === "member" && "hidden lg:block")}
        >
          {getRole(role).description}
        </Text>
        {role === "member" ? null : (
          <Text variant="small" tone="secondary">
            They&apos;ll need to confirm their email address to accept. If they
            can&apos;t confirm it, invite them as a member and give them the
            role once they&apos;ve joined.
          </Text>
        )}
      </div>
    </div>
  );
}
