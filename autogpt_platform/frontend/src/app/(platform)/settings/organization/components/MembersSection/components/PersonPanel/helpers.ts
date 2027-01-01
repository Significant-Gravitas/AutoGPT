import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";

import { flagsToRole, type OrgRole } from "../../../../roleAccess";
import { wordsFor } from "../../helpers";

export const OWNER_DESCRIPTION =
  "Everything, including roles and the plan. One person.";

// What a person can do for the reader, who manages nobody. Only the owner
// removes someone who holds a role, so a billing manager isn't told an admin
// can.
export function whatTheyDo(
  member: OrgMemberResponse,
  viewer: OrgMemberResponse,
  orgName: string,
) {
  const { They, verb } = wordsFor(member);
  const isPlainViewer = flagsToRole(viewer) === "member";
  if (member.is_owner)
    return `${They} ${verb("owns", "own")} ${orgName}. Ask about roles, the plan, or anything an admin can't do.`;
  switch (flagsToRole(member)) {
    case "admin":
      return isPlainViewer
        ? `${They} can invite people, add you to a private team, start a team and remove you from ${orgName}.`
        : `${They} can invite people, add you to a private team and start a team.`;
    case "admin_billing":
      return isPlainViewer
        ? `${They} can invite people, add you to a private team, start a team and remove you from ${orgName}, and ${verb("looks", "look")} after seats and credits.`
        : `${They} can invite people, add you to a private team and start a team, and ${verb("looks", "look")} after seats and credits.`;
    case "billing_manager":
      return `${They} ${verb("looks", "look")} after seats, credits and what things cost.`;
    case "member":
      return isPlainViewer
        ? `${They} ${verb("is", "are")} a member, like you.`
        : `${They} ${verb("is", "are")} a member.`;
  }
}

interface OwnRole {
  title: string;
  detail: string;
}

export function ownRole(role: OrgRole, orgName: string): OwnRole {
  switch (role) {
    case "admin":
      return {
        title: "You're an admin",
        detail: `You invite and remove people, manage every team and can rename ${orgName}.`,
      };
    case "admin_billing":
      return {
        title: "You're an admin and billing manager",
        detail: `You invite and remove people, manage every team, can rename ${orgName} and see its credits.`,
      };
    case "billing_manager":
      return {
        title: "You're a billing manager",
        detail: "You see the plan, seats, credits and all spend.",
      };
    case "member":
      return {
        title: "You're a member",
        detail: "You make and run workflows, chats and files in your teams.",
      };
  }
}
