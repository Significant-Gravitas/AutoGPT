"use client";

import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";

import { useOpened } from "../useOpened";
import { HandoverDialog } from "./HandoverDialog/HandoverDialog";
import { LeaveDialog } from "./LeaveDialog/LeaveDialog";
import { PersonPanel } from "./PersonPanel/PersonPanel";
import { RemoveMemberDialog } from "./RemoveMemberDialog/RemoveMemberDialog";

interface Props {
  org: OrgResponse;
  members: OrgMemberResponse[];
  // Undefined where the viewer can't read them.
  invitations: InvitationResponse[] | undefined;
  currentMember: OrgMemberResponse;
  ownerName: string;
  plan: OrgPlanResponse | undefined;
  // The person's user id: their role can change while the panel is open.
  panel: ReturnType<typeof useOpened<string>>;
  onHandedOver: (newOwner: OrgMemberResponse) => void;
}

// A person, and what the panel about them leads to. Each closes the panel.
export function PersonDialogs({
  org,
  members,
  invitations,
  currentMember,
  ownerName,
  plan,
  panel,
  onHandedOver,
}: Props) {
  const removal = useOpened<OrgMemberResponse>();
  const handover = useOpened<OrgMemberResponse>();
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
          isAlone={members.length === 1}
          isOpen={panel.isOpen}
          onClose={panel.close}
          onHandOver={() => {
            panel.close();
            handover.open(opened);
          }}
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
      {handover.item ? (
        <HandoverDialog
          key={`handover-${handover.key}`}
          org={org}
          member={handover.item}
          owner={currentMember}
          plan={plan}
          isOpen={handover.isOpen}
          onClose={handover.close}
          onHandedOver={() => {
            if (handover.item) onHandedOver(handover.item);
            handover.close();
          }}
        />
      ) : null}
      {leaving.item && owner ? (
        <LeaveDialog
          key={`leaving-${leaving.key}`}
          org={org}
          leaver={currentMember}
          owner={owner}
          members={members}
          invitations={invitations}
          isOpen={leaving.isOpen}
          onClose={leaving.close}
        />
      ) : null}
    </>
  );
}
