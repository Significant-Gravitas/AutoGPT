"use client";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";

import { DangerZoneSection } from "../DangerZoneSection/DangerZoneSection";
import { InvitationsSection } from "../InvitationsSection/InvitationsSection";
import { MembersComputersSection } from "../MembersComputersSection/MembersComputersSection";
import { MembersSection } from "../MembersSection/MembersSection";
import { OrgProfileSection } from "../OrgProfileSection/OrgProfileSection";
import { TeamSpendSection } from "../TeamSpendSection/TeamSpendSection";
import { TeamsSection } from "../TeamsSection/TeamsSection";
import { useTeamOrgSettings } from "./useTeamOrgSettings";

interface Props {
  org: OrgResponse;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
  isOwner: boolean;
  isAdmin: boolean;
  onOrgChanged: () => void;
  onMembersChanged: () => unknown;
}

export function TeamOrgSettings({
  org,
  members,
  currentMember,
  isOwner,
  isAdmin,
  onOrgChanged,
  onMembersChanged,
}: Props) {
  const { activeTab, canSeeInvitations, hasSpendTab, handleTabChange } =
    useTeamOrgSettings({ isAdmin });

  return (
    <TabsLine value={activeTab} onValueChange={handleTabChange}>
      <div className="overflow-x-auto">
        <TabsLineList className="w-max min-w-full">
          <TabsLineTrigger value="profile">General</TabsLineTrigger>
          <TabsLineTrigger value="members">Members</TabsLineTrigger>
          {canSeeInvitations ? (
            <TabsLineTrigger value="invitations">Invitations</TabsLineTrigger>
          ) : null}
          <TabsLineTrigger value="teams">Teams</TabsLineTrigger>
          {hasSpendTab ? (
            <TabsLineTrigger value="billing">Spend</TabsLineTrigger>
          ) : null}
        </TabsLineList>
      </div>

      <TabsLineContent value="profile">
        <div className="flex flex-col gap-8">
          <OrgProfileSection
            org={org}
            isAdmin={isAdmin}
            onSaved={onOrgChanged}
          />
          <MembersComputersSection
            org={org}
            isAdmin={isAdmin}
            onSaved={onOrgChanged}
          />
          <DangerZoneSection
            org={org}
            members={members}
            currentMember={currentMember}
            onTransferred={() => {
              onMembersChanged();
              onOrgChanged();
            }}
          />
        </div>
      </TabsLineContent>

      <TabsLineContent value="members">
        <MembersSection
          org={org}
          members={members}
          currentMember={currentMember}
          isAdmin={isAdmin}
          isOwner={isOwner}
          onInvite={() => handleTabChange("invitations")}
        />
      </TabsLineContent>

      {canSeeInvitations ? (
        <TabsLineContent value="invitations">
          <InvitationsSection
            orgId={org.id}
            isAdmin={isAdmin}
            isOwner={isOwner}
          />
        </TabsLineContent>
      ) : null}

      <TabsLineContent value="teams">
        <TeamsSection
          orgId={org.id}
          orgMembers={members}
          currentMember={currentMember}
        />
      </TabsLineContent>

      {hasSpendTab ? (
        <TabsLineContent value="billing">
          <TeamSpendSection orgId={org.id} />
        </TabsLineContent>
      ) : null}
    </TabsLine>
  );
}
