"use client";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";

import { MembersComputersSection } from "../MembersComputersSection/MembersComputersSection";
import { MembersSection } from "../MembersSection/MembersSection";
import { OrgHeader } from "../OrgHeader/OrgHeader";
import { TeamSpendSection } from "../TeamSpendSection/TeamSpendSection";
import { TeamsSection } from "../TeamsSection/TeamsSection";
import { SPEND_TAB, TEAMS_TAB } from "./helpers";
import { useTeamOrgSettings } from "./useTeamOrgSettings";

interface Props {
  org: OrgResponse;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
  isOwner: boolean;
  isAdmin: boolean;
  onOrgChanged: () => void;
}

export function TeamOrgSettings({
  org,
  members,
  currentMember,
  isOwner,
  isAdmin,
  onOrgChanged,
}: Props) {
  const { activeTab, hasSpendTab, setTab } = useTeamOrgSettings();

  return (
    <div className="flex flex-col gap-6">
      <OrgHeader
        org={org}
        members={members}
        currentMember={currentMember}
        isAdmin={isAdmin}
        onSaved={onOrgChanged}
      />
      <TabsLine value={activeTab} onValueChange={setTab}>
        <div className="overflow-x-auto">
          <TabsLineList className="w-max min-w-full">
            <TabsLineTrigger value="members">Members</TabsLineTrigger>
            <TabsLineTrigger value={TEAMS_TAB}>Teams</TabsLineTrigger>
            {hasSpendTab ? (
              <TabsLineTrigger value={SPEND_TAB}>Spend</TabsLineTrigger>
            ) : null}
          </TabsLineList>
        </div>

        <TabsLineContent value="members">
          <div className="flex flex-col gap-10">
            <MembersSection
              org={org}
              members={members}
              currentMember={currentMember}
              isAdmin={isAdmin}
              isOwner={isOwner}
            />
            <MembersComputersSection
              org={org}
              isAdmin={isAdmin}
              onSaved={onOrgChanged}
            />
          </div>
        </TabsLineContent>

        <TabsLineContent value={TEAMS_TAB}>
          <TeamsSection
            orgId={org.id}
            orgMembers={members}
            currentMember={currentMember}
          />
        </TabsLineContent>

        {hasSpendTab ? (
          <TabsLineContent value={SPEND_TAB}>
            <TeamSpendSection orgId={org.id} />
          </TabsLineContent>
        ) : null}
      </TabsLine>
    </div>
  );
}
