"use client";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { OrgRoleSelect } from "../OrgRoleSelect/OrgRoleSelect";
import { flagsToRole, roleLabel } from "../OrgRoleSelect/roleAccess";
import { memberActions } from "./helpers";
import { useMembersSection } from "./useMembersSection";

interface Props {
  orgId: string;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
  isAdmin: boolean;
  isOwner: boolean;
  onChanged: () => unknown;
}

export function MembersSection({
  orgId,
  members,
  currentMember,
  isAdmin,
  isOwner,
  onChanged,
}: Props) {
  const {
    memberToRemove,
    setMemberToRemove,
    pendingRole,
    isUpdatingRole,
    isRemoving,
    handleRoleChange,
    handleRemoveConfirmed,
  } = useMembersSection({ orgId, onChanged });

  return (
    <section className="flex flex-col gap-4" data-testid="org-members-section">
      <Text variant="h4" as="h2">
        Members ({members.length})
      </Text>
      <ul className="flex flex-col divide-y divide-separator">
        {members.map((member) => {
          const isSelf = member.user_id === currentMember?.user_id;
          const { canRemove, canChangeRole } = memberActions(member, {
            isSelf,
            isAdmin,
            isOwner,
          });
          const role =
            pendingRole?.userId === member.user_id
              ? pendingRole.role
              : flagsToRole(member);
          return (
            <li
              key={member.user_id}
              className="flex flex-wrap items-center gap-x-3 gap-y-2 py-3"
              data-testid="org-member-row"
            >
              <div className="flex min-w-0 flex-1 basis-56 items-center gap-3">
                <Avatar className="size-8 shrink-0">
                  <AvatarFallback className="text-caption">
                    {(member.name || member.email).charAt(0).toUpperCase()}
                  </AvatarFallback>
                </Avatar>
                <div className="flex min-w-0 flex-1 flex-col">
                  <span className="truncate text-body font-medium">
                    {member.name || member.email}
                    {isSelf ? " (you)" : ""}
                  </span>
                  <span className="truncate text-caption text-foreground-tertiary">
                    {member.email}
                  </span>
                </div>
              </div>
              <div className="ml-auto flex items-center gap-3 empty:hidden">
                {member.is_owner ? (
                  <Badge variant="info">Owner</Badge>
                ) : canChangeRole ? (
                  <OrgRoleSelect
                    id={`role-${member.user_id}`}
                    ariaLabel={`Role for ${member.name || member.email}`}
                    value={role}
                    onChange={(nextRole) => handleRoleChange(member, nextRole)}
                    disabled={isUpdatingRole}
                  />
                ) : role !== "member" ? (
                  <Badge variant="info">{roleLabel(role)}</Badge>
                ) : null}
                {canRemove ? (
                  <Button
                    variant="ghost"
                    size="small"
                    aria-label={`Remove ${member.name || member.email}`}
                    onClick={() => setMemberToRemove(member)}
                  >
                    Remove
                  </Button>
                ) : null}
              </div>
            </li>
          );
        })}
      </ul>

      <Dialog
        title="Remove member"
        styling={{ maxWidth: "26rem" }}
        controlled={{
          isOpen: Boolean(memberToRemove),
          set: (open) => {
            if (!open && !isRemoving) setMemberToRemove(null);
          },
        }}
      >
        <Dialog.Content>
          <Text variant="body">
            Remove {memberToRemove?.name || memberToRemove?.email} from this
            organization? Workflows others here use go to its owner or a
            teammate. Everything else they have here, including their chats,
            files, runs and experts, is deleted. This can&apos;t be undone.
          </Text>
          <div className="flex justify-end gap-2 pt-4">
            <Button
              variant="secondary"
              onClick={() => setMemberToRemove(null)}
              disabled={isRemoving}
            >
              Cancel
            </Button>
            <Button
              variant="destructive"
              loading={isRemoving}
              onClick={handleRemoveConfirmed}
            >
              Remove member
            </Button>
          </div>
        </Dialog.Content>
      </Dialog>
    </section>
  );
}
