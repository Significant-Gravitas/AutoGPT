"use client";

import { useState } from "react";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import { rosterUnavailableHint } from "../../helpers";
import { TeamProfileForm } from "./TeamProfileForm";
import { useTeamManagePanel } from "./useTeamManagePanel";

const ROLE_OPTIONS = [
  { value: "member", label: "Member" },
  { value: "admin", label: "Admin" },
];

interface Props {
  orgId: string;
  team: TeamResponse;
  orgMembers: OrgMemberResponse[];
  currentUserId: string | undefined;
  orgIsAdmin: boolean;
  onChanged: () => void;
  onDone: () => void;
  onLeft: () => void;
}

export function TeamManagePanel({
  orgId,
  team,
  orgMembers,
  currentUserId,
  orgIsAdmin,
  onChanged,
  onDone,
  onLeft,
}: Props) {
  const [selectedUserId, setSelectedUserId] = useState("");
  const {
    members,
    isLoading,
    isError,
    isRosterHidden,
    canManage,
    currentTeamMember,
    memberToRemove,
    setMemberToRemove,
    isLeaveOpen,
    setIsLeaveOpen,
    isAdding,
    isUpdatingRole,
    isRemoving,
    isLeaving,
    handleAddMember,
    handleRoleChange,
    handleRemoveConfirmed,
    handleLeaveConfirmed,
  } = useTeamManagePanel({
    orgId,
    wsId: team.id,
    currentUserId,
    orgIsAdmin,
    onChanged,
    onLeft,
  });

  const availableMembers = orgMembers.filter(
    (om) => !members.some((tm) => tm.user_id === om.user_id),
  );
  const addOptions = availableMembers.map((om) => ({
    value: om.user_id,
    label: om.name || om.email,
  }));

  function handleAdd() {
    const picked = addOptions.find((o) => o.value === selectedUserId);
    if (!picked) return;
    handleAddMember(picked.value, picked.label);
    setSelectedUserId("");
  }

  return (
    <div
      className="flex flex-col gap-4 rounded-lg bg-surface-muted p-4"
      data-testid="team-manage-panel"
    >
      <div className="flex justify-end">
        <Button
          variant="ghost"
          size="small"
          onClick={onDone}
          data-testid="team-done-button"
        >
          Done
        </Button>
      </div>

      {canManage ? (
        <TeamProfileForm orgId={orgId} team={team} onSaved={onChanged} />
      ) : null}

      <div className="flex flex-col gap-2">
        <Text variant="large" weight="medium" as="h4">
          {isError ? "Team members" : `Team members (${members.length})`}
        </Text>
        {isLoading ? (
          <Text variant="small" className="text-foreground-tertiary">
            Loading members…
          </Text>
        ) : isError ? (
          <Text variant="small" tone="muted" data-testid="team-manage-hint">
            {rosterUnavailableHint(team, isRosterHidden)}
          </Text>
        ) : (
          <ul className="flex flex-col divide-y divide-separator">
            {members.map((member) => {
              const isSelf = member.user_id === currentUserId;
              return (
                <li
                  key={member.user_id}
                  className="flex flex-wrap items-center gap-x-3 gap-y-2 py-2"
                  data-testid="team-member-row"
                >
                  <div className="flex min-w-0 flex-1 basis-40 flex-col">
                    <span className="truncate text-body font-medium">
                      {member.name || member.email}
                      {isSelf ? " (you)" : ""}
                    </span>
                    <span className="truncate text-caption text-foreground-tertiary">
                      {member.email}
                    </span>
                  </div>
                  {canManage && !isSelf ? (
                    <div className="ml-auto flex items-center gap-3">
                      <Select
                        id={`team-role-${team.id}-${member.user_id}`}
                        label=""
                        hideLabel
                        size="small"
                        wrapperClassName="!mb-0 w-32"
                        value={member.is_admin ? "admin" : "member"}
                        onValueChange={(role) => handleRoleChange(member, role)}
                        options={ROLE_OPTIONS}
                        disabled={isUpdatingRole}
                      />
                      <Button
                        variant="ghost"
                        size="small"
                        onClick={() => setMemberToRemove(member)}
                      >
                        Remove
                      </Button>
                    </div>
                  ) : member.is_admin ? (
                    <Badge variant="info">Admin</Badge>
                  ) : null}
                </li>
              );
            })}
          </ul>
        )}
      </div>

      {canManage && !isLoading && !isError && addOptions.length > 0 ? (
        <div className="flex flex-wrap items-end gap-2">
          <Select
            id={`team-add-member-${team.id}`}
            label="Add a member"
            placeholder="Select an org member"
            wrapperClassName="!mb-0 w-64"
            value={selectedUserId}
            onValueChange={setSelectedUserId}
            options={addOptions}
          />
          <Button
            variant="secondary"
            onClick={handleAdd}
            loading={isAdding}
            disabled={!selectedUserId}
          >
            Add
          </Button>
        </div>
      ) : null}

      {currentTeamMember && !team.is_default ? (
        <div>
          <Button
            variant="secondary"
            onClick={() => setIsLeaveOpen(true)}
            data-testid="team-leave-button"
          >
            Leave team
          </Button>
        </div>
      ) : null}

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
            Remove {memberToRemove?.name || memberToRemove?.email} from{" "}
            {team.name}? Workflows others in the team use go to someone in it.
            Everything else they have in this team, including their chats,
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

      <Dialog
        title="Leave team"
        styling={{ maxWidth: "26rem" }}
        controlled={{
          isOpen: isLeaveOpen,
          set: (open) => {
            if (!open && !isLeaving) setIsLeaveOpen(false);
          },
        }}
      >
        <Dialog.Content>
          <Text variant="body">
            Leave {team.name}? Workflows others in the team use go to someone in
            it. Everything else you have in this team, including your chats,
            files, runs and experts, is deleted. This can&apos;t be undone.
          </Text>
          <div className="flex justify-end gap-2 pt-4">
            <Button
              variant="secondary"
              onClick={() => setIsLeaveOpen(false)}
              disabled={isLeaving}
            >
              Cancel
            </Button>
            <Button
              variant="destructive"
              loading={isLeaving}
              onClick={handleLeaveConfirmed}
            >
              Leave team
            </Button>
          </div>
        </Dialog.Content>
      </Dialog>
    </div>
  );
}
