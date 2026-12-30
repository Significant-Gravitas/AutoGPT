"use client";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";

import { useOpened } from "../useOpened";
import { LeaveDialog } from "./LeaveDialog/LeaveDialog";
import { PersonPanel } from "./PersonPanel/PersonPanel";
import { RemoveMemberDialog } from "./RemoveMemberDialog/RemoveMemberDialog";

interface Props {
  org: OrgResponse;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse;
  ownerName: string;
  plan: OrgPlanResponse | undefined;
  // The person's user id: their role can change while the panel is open.
  panel: ReturnType<typeof useOpened<string>>;
}

// A person, and what the panel about them leads to. Each closes the panel.
export function PersonDialogs({
  org,
  members,
  currentMember,
  ownerName,
  plan,
  panel,
}: Props) {
  const removal = useOpened<OrgMemberResponse>();
  const leaving = useOpened<true>();
  const opened = members.find((member) => member.user_id === panel.item);
  const owner = members.find((member) => member.is_owner);

  return (
    <>
      {opened ? (
        <PersonPanel
          key={`person-${panel.key}`}
          org={org}
          member={opened}
          currentMember={currentMember}
          ownerName={ownerName}
          plan={plan}
          isOpen={panel.isOpen}
          onClose={panel.close}
          onLeave={() => {
            panel.close();
            leaving.open(true);
          }}
          onRemove={() => {
            panel.close();
            removal.open(opened);
          }}
        />
      ) : null}
      {removal.item ? (
        <RemoveMemberDialog
          key={`removal-${removal.key}`}
          org={org}
          member={removal.item}
          plan={plan}
          ownerForReader={currentMember.is_owner ? "you" : ownerName}
          isOpen={removal.isOpen}
          onClose={removal.close}
        />
      ) : null}
      {leaving.item && owner ? (
        <LeaveDialog
          key={`leaving-${leaving.key}`}
          org={org}
          leaver={currentMember}
          owner={owner}
          members={members}
          isOpen={leaving.isOpen}
          onClose={leaving.close}
        />
      ) : null}
    </>
  );
}
