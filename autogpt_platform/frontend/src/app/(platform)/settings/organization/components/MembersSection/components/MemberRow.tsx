import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { cn } from "@/lib/utils";

import { OrgRoleSelect } from "../../OrgRoleSelect/OrgRoleSelect";
import { flagsToRole, type OrgRole } from "../../OrgRoleSelect/roleAccess";
import { formatDate, memberRoleLabel, personName } from "../helpers";
import { ListRow } from "./ListRow";

interface Props {
  member: OrgMemberResponse;
  isSelf: boolean;
  canRemove: boolean;
  canChangeRole: boolean;
  // The role being saved, shown from the moment it is picked.
  pendingRole: OrgRole | null;
  isUpdatingRole: boolean;
  onRoleChange: (role: OrgRole) => void;
  onRemove: () => void;
}

export function MemberRow({
  member,
  isSelf,
  canRemove,
  canChangeRole,
  pendingRole,
  isUpdatingRole,
  onRoleChange,
  onRemove,
}: Props) {
  const name = personName(member);
  const role = flagsToRole(member);
  return (
    <li data-testid="org-member-row">
      <ListRow
        picture={
          <Avatar className="size-8">
            <AvatarFallback size={32}>{name}</AvatarFallback>
          </Avatar>
        }
        title={isSelf ? `${name} (you)` : name}
        titleTone="primary"
        isTitleStrong
        detail={member.email}
        phoneShows="role"
        role={
          canChangeRole ? (
            <OrgRoleSelect
              id={`role-${member.user_id}`}
              ariaLabel={`Role for ${name}`}
              value={pendingRole ?? role}
              onChange={onRoleChange}
              disabled={isUpdatingRole}
              selectClassName="w-36"
            />
          ) : (
            <span
              className={cn(
                member.is_owner || role !== "member"
                  ? "text-foreground-body"
                  : "text-foreground-tertiary",
              )}
            >
              {memberRoleLabel(member)}
            </span>
          )
        }
        when={
          <span className="text-foreground-tertiary">
            {formatDate(member.joined_at)}
          </span>
        }
        end={
          canRemove ? (
            <Button
              variant="ghost"
              size="xs"
              aria-label={`Remove ${name}`}
              onClick={onRemove}
            >
              Remove
            </Button>
          ) : null
        }
      />
    </li>
  );
}
