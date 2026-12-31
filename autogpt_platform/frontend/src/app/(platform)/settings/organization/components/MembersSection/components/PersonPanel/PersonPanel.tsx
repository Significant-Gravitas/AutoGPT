"use client";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import Avatar, { AvatarFallback } from "@/components/atoms/Avatar/Avatar";

import { formatDate, memberRoleLabel, personName } from "../../helpers";
import { hasBilling } from "../../plan";
import { SidePanel } from "../SidePanel";
import { ContactPerson } from "./components/ContactPerson";
import { ManagePerson } from "./components/ManagePerson";
import { OwnRow } from "./components/OwnRow";

interface Props {
  org: OrgResponse;
  member: OrgMemberResponse;
  currentMember: OrgMemberResponse;
  ownerName: string;
  plan: OrgPlanResponse | undefined;
  isAlone: boolean;
  isOpen: boolean;
  onClose: () => void;
  onHandOver: () => void;
  onLeave: () => void;
  onRemove: () => void;
}

export function PersonPanel({
  org,
  member,
  currentMember,
  ownerName,
  plan,
  isAlone,
  isOpen,
  onClose,
  onHandOver,
  onLeave,
  onRemove,
}: Props) {
  const name = personName(member);
  const isSelf = member.user_id === currentMember.user_id;
  const isManager = currentMember.is_owner || currentMember.is_admin;
  const isContact = !isSelf && !isManager;

  return (
    <SidePanel
      isOpen={isOpen}
      onClose={onClose}
      picture={
        <Avatar className="size-12">
          <AvatarFallback size={48}>{name}</AvatarFallback>
        </Avatar>
      }
      title={isSelf ? `${name} (you)` : name}
      detail={
        isContact
          ? `${memberRoleLabel(member)} · ${member.email}`
          : `${member.email} · Joined ${formatDate(member.joined_at)}`
      }
    >
      {isSelf ? (
        <OwnRow
          orgName={org.name}
          member={member}
          ownerName={ownerName}
          hasBilling={hasBilling(plan)}
          isAlone={isAlone}
          onLeave={onLeave}
        />
      ) : isManager ? (
        <ManagePerson
          org={org}
          member={member}
          isOwner={currentMember.is_owner}
          ownerName={ownerName}
          onRoleSaved={onClose}
          onHandOver={onHandOver}
          onRemove={onRemove}
        />
      ) : (
        <ContactPerson
          orgName={org.name}
          member={member}
          viewer={currentMember}
        />
      )}
    </SidePanel>
  );
}
