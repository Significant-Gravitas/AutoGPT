import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";

import { flagsToRole } from "../../OrgRoleSelect/roleAccess";
import {
  formatDate,
  memberRoleLabel,
  memberRowId,
  personName,
} from "../helpers";
import { ListRow } from "./ListRow";

interface Props {
  member: OrgMemberResponse;
  isSelf: boolean;
  onOpen: () => void;
}

export function MemberRow({ member, isSelf, onOpen }: Props) {
  const name = personName(member);
  const hasRole = member.is_owner || flagsToRole(member) !== "member";
  return (
    <li data-testid="org-member-row">
      <ListRow
        onOpen={onOpen}
        buttonId={memberRowId(member)}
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
          <span
            className={
              hasRole ? "text-foreground-body" : "text-foreground-tertiary"
            }
          >
            {memberRoleLabel(member)}
          </span>
        }
        when={
          <span className="text-foreground-tertiary">
            {formatDate(member.joined_at)}
          </span>
        }
      />
    </li>
  );
}
