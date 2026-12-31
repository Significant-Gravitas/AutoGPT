"use client";

import { UserAdd01Icon } from "@hugeicons/core-free-icons";
import { useId, useState } from "react";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";

import { AloneCard } from "./components/AloneCard";
import { GroupHeading } from "./components/GroupHeading";
import { HandedOverCard } from "./components/HandedOverCard";
import { InvitationGroups } from "./components/InvitationGroups";
import { InvitationPanel } from "./components/InvitationPanel/InvitationPanel";
import { InviteDialog } from "./components/InviteDialog/InviteDialog";
import { MemberRow } from "./components/MemberRow";
import { MembersLine } from "./components/MembersLine";
import { NewOwnerCard } from "./components/NewOwnerCard/NewOwnerCard";
import { PlanAction } from "./components/PlanAction";
import { PersonDialogs } from "./components/PersonDialogs";
import { MEMBERS_SECTION_ID, membersHeading } from "./helpers";
import { canTakeInvitations, isPlanStopped } from "./plan";
import { useInviteAddress } from "./useInviteAddress";
import { useLastSeenOwner } from "./useLastSeenOwner";
import { useMembersSection } from "./useMembersSection";
import { useOpened } from "./useOpened";

interface Props {
  org: OrgResponse;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
  isAdmin: boolean;
  isOwner: boolean;
}

export function MembersSection({
  org,
  members,
  currentMember,
  isAdmin,
  isOwner,
}: Props) {
  const list = useMembersSection({ org, members, currentMember, isAdmin });
  const panel = useOpened<string>();
  const invitationPanel = useOpened<InvitationResponse>({
    isDroppedWhenClosed: true,
  });
  const inviting = useOpened<true>({ isDroppedWhenClosed: true });
  const [handedTo, setHandedTo] = useState<OrgMemberResponse | null>(null);
  const lastSeen = useLastSeenOwner({ orgId: org.id, members, currentMember });
  const { plan } = list;
  const lineID = useId();
  const doesPlanAllow = canTakeInvitations(plan);
  // Who is invited already decides what an address gets, so it comes first.
  const canInviteNow = doesPlanAllow && list.hasInvitations;
  useInviteAddress({
    canInvite:
      isAdmin && (list.isPlanLoading || list.isLoadingInvitations)
        ? null
        : isAdmin && canInviteNow,
    onInvite: () => inviting.open(true),
  });
  const isAlone =
    members.length === 1 &&
    list.invitedCount === 0 &&
    !list.isLoadingInvitations;

  return (
    <section
      id={MEMBERS_SECTION_ID}
      tabIndex={-1}
      aria-label="Members"
      className="flex flex-col gap-5 focus:outline-none"
      data-testid="org-members-section"
    >
      {currentMember && handedTo && !isOwner ? (
        <HandedOverCard
          orgName={org.name}
          newOwner={handedTo}
          currentMember={currentMember}
          members={members}
          plan={plan}
          onDone={() => setHandedTo(null)}
        />
      ) : null}
      {currentMember && lastSeen.isNewOwner ? (
        <NewOwnerCard
          org={org}
          currentMember={currentMember}
          previousOwner={lastSeen.previousOwner}
          plan={plan}
          onDone={lastSeen.dismiss}
        />
      ) : null}
      <div className="flex flex-col gap-4">
        <div className="flex items-start justify-between gap-4">
          <div className="flex min-w-0 flex-col gap-1">
            <Text variant="h4" as="h2">
              {membersHeading(members.length, list.invitedCount)}
            </Text>
            {list.isPlanLoading ? (
              <Skeleton className="h-4 w-56" />
            ) : (
              <Text id={lineID} variant="small" as="div" tone="secondary">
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
              aria-describedby={doesPlanAllow ? undefined : lineID}
              onClick={() => inviting.open(true)}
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
        teamNamesOf={list.teamNamesOf}
        isLoading={list.isLoadingInvitations}
        hasFailed={list.hasInvitationsFailed}
        isRetrying={list.isRetryingInvitations}
        onRetry={() => void list.refetchInvitations()}
        showAll={list.isSearching}
        onOpen={invitationPanel.open}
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
            {list.shownMembers.map((member) => (
              <MemberRow
                key={member.user_id}
                member={member}
                isSelf={member.user_id === currentMember?.user_id}
                onOpen={() => panel.open(member.user_id)}
              />
            ))}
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
          onInvite={() => inviting.open(true)}
        />
      ) : null}

      {inviting.item ? (
        <InviteDialog
          key={`invite-${inviting.key}`}
          org={org}
          members={members}
          invitations={list.invitations}
          teams={list.teams}
          plan={plan}
          isOwner={isOwner}
          ownerName={list.ownerName}
          isOpen={inviting.isOpen}
          onClose={inviting.close}
        />
      ) : null}
      {invitationPanel.item ? (
        <InvitationPanel
          key={`invitation-${invitationPanel.key}`}
          org={org}
          invitation={invitationPanel.item}
          teamNames={list.teamNamesOf(invitationPanel.item)}
          plan={plan}
          isOwner={isOwner}
          isAdmin={isAdmin}
          ownerName={list.ownerName}
          whoInvites={list.whoInvites}
          isOpen={invitationPanel.isOpen}
          onClose={invitationPanel.close}
        />
      ) : null}
      {currentMember ? (
        <PersonDialogs
          org={org}
          members={members}
          currentMember={currentMember}
          ownerName={list.ownerName}
          plan={plan}
          waiting={list.allWaiting}
          panel={panel}
          onHandedOver={setHandedTo}
        />
      ) : null}
    </section>
  );
}
