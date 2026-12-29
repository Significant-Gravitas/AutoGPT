"use client";

import { UserAdd01Icon } from "@hugeicons/core-free-icons";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";

import { AloneCard } from "./components/AloneCard";
import { GroupHeading } from "./components/GroupHeading";
import { InvitationGroups } from "./components/InvitationGroups";
import { MemberRow } from "./components/MemberRow";
import { MembersLine } from "./components/MembersLine";
import { MembersSkeleton } from "./components/MembersSkeleton";
import { PlanAction } from "./components/PlanAction";
import { RemoveMemberDialog } from "./components/RemoveMemberDialog";
import { memberActions, membersHeading } from "./helpers";
import { canTakeInvitations, isPlanStopped } from "./plan";
import { useMemberActions } from "./useMemberActions";
import { useMembersSection } from "./useMembersSection";

interface Props {
  org: OrgResponse;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
  isAdmin: boolean;
  isOwner: boolean;
  onInvite: () => void;
}

export function MembersSection({
  org,
  members,
  currentMember,
  isAdmin,
  isOwner,
  onInvite,
}: Props) {
  const list = useMembersSection({ org, members, currentMember, isAdmin });
  const actions = useMemberActions(org.id);
  const { plan } = list;
  const canInviteNow = canTakeInvitations(plan);
  const isAlone = members.length === 1 && list.invitedCount === 0;

  if (list.isLoading) return <MembersSkeleton />;

  return (
    <section className="flex flex-col gap-5" data-testid="org-members-section">
      <div className="flex flex-col gap-4">
        <div className="flex items-start justify-between gap-4">
          <div className="flex min-w-0 flex-col gap-1">
            <Text variant="h4" as="h2">
              {membersHeading(members.length, list.invitedCount)}
            </Text>
            {list.isPlanLoading ? (
              <Skeleton className="h-4 w-56" />
            ) : (
              <Text variant="small" as="div" tone="secondary">
                <MembersLine
                  plan={plan}
                  orgName={org.name}
                  memberCount={members.length}
                  whomToAsk={list.whomToAsk}
                  isPlainMember={list.isPlainMember}
                  canInvite={isAdmin}
                  nextToEnd={list.nextToEnd}
                />
              </Text>
            )}
          </div>
          {isAdmin ? (
            <Button
              size="small"
              leadingIcon={UserAdd01Icon}
              disabled={!canInviteNow}
              onClick={onInvite}
            >
              Invite
            </Button>
          ) : null}
        </div>
        {plan && isPlanStopped(plan) ? (
          <PlanAction
            plan={plan}
            ownerName={list.ownerName}
            askOwnerHref={list.askOwnerHref}
          />
        ) : null}
      </div>

      {list.hasSearch ? (
        <SearchInput
          size="small"
          value={list.search}
          onChange={list.setSearch}
          placeholder="Search name or email"
          className="lg:max-w-72"
        />
      ) : null}

      <InvitationGroups
        waiting={list.waiting}
        expired={list.expired}
        teams={list.teams}
        hasFailed={list.hasInvitationsFailed}
        isRetrying={list.isRetryingInvitations}
        onRetry={() => void list.refetchInvitations()}
        showAll={list.isSearching}
      />

      {list.shownMembers.length > 0 ? (
        <div className="flex flex-col gap-1">
          <GroupHeading
            title={list.hasInvitationGroups ? "Members" : undefined}
            withColumns
          />
          <ul
            aria-label="Members"
            className="flex flex-col divide-y divide-separator"
          >
            {list.shownMembers.map((member) => {
              const isSelf = member.user_id === currentMember?.user_id;
              return (
                <MemberRow
                  key={member.user_id}
                  member={member}
                  isSelf={isSelf}
                  {...memberActions(member, { isSelf, isAdmin, isOwner })}
                  pendingRole={
                    actions.pendingRole?.userId === member.user_id
                      ? actions.pendingRole.role
                      : null
                  }
                  isUpdatingRole={actions.isUpdatingRole}
                  onRoleChange={(role) =>
                    actions.handleRoleChange(member, role)
                  }
                  onRemove={() => actions.setMemberToRemove(member)}
                />
              );
            })}
          </ul>
        </div>
      ) : null}

      {list.isNobodyFound ? (
        <Text variant="body" tone="secondary">
          Nobody matches “{list.search.trim()}”.
        </Text>
      ) : null}

      {isAlone && isAdmin && canInviteNow ? (
        <AloneCard
          countsSeats={plan?.state !== "not_required"}
          onInvite={onInvite}
        />
      ) : null}

      <RemoveMemberDialog
        member={actions.memberToRemove}
        isRemoving={actions.isRemoving}
        onCancel={() => actions.setMemberToRemove(null)}
        onConfirm={actions.handleRemoveConfirmed}
      />
    </section>
  );
}
