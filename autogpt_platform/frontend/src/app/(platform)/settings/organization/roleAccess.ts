// Org role ladder. Each selectable role maps to the two backend boolean flags
// (is_admin, is_billing_manager). Every role starts from a plain member's
// access, and admin and billing each add to it. They are DISJOINT capabilities
// in the enforced permission matrix (autogpt_libs/auth/permissions.py:
// MANAGE_BILLING is owner + billing_manager only — admins do NOT get it), so
// all four flag combinations are meaningful roles.
//
// The descriptions below follow _ORG_PERMISSIONS in
// autogpt_libs/auth/permissions.py; keep them in sync if that map changes.

export const ORG_ROLE_VALUES = [
  "member",
  "billing_manager",
  "admin",
  "admin_billing",
] as const;

export type OrgRole = (typeof ORG_ROLE_VALUES)[number];

export interface OrgRoleFlags {
  is_admin: boolean;
  is_billing_manager: boolean;
}

export interface OrgRoleDefinition {
  value: OrgRole;
  label: string;
  // In a sentence: "Keep as billing manager", "is now a billing manager".
  name: string;
  withArticle: string;
  plural: string;
  description: string;
  flags: OrgRoleFlags;
}

export const ORG_ROLES: OrgRoleDefinition[] = [
  {
    value: "member",
    label: "Member",
    name: "member",
    withArticle: "a member",
    plural: "members",
    description:
      "Chats, workflows and files in their teams. Can't manage people, teams or billing.",
    flags: { is_admin: false, is_billing_manager: false },
  },
  {
    value: "billing_manager",
    label: "Billing manager",
    name: "billing manager",
    withArticle: "a billing manager",
    plural: "billing managers",
    description:
      "A member who also sees the plan, seats, credits and all spend. Can't manage people or teams.",
    flags: { is_admin: false, is_billing_manager: true },
  },
  {
    value: "admin",
    label: "Admin",
    name: "admin",
    withArticle: "an admin",
    plural: "admins",
    description:
      "A member who also invites people, removes members and manages every team. Can't change roles or see credits.",
    flags: { is_admin: true, is_billing_manager: false },
  },
  {
    value: "admin_billing",
    label: "Admin & billing",
    name: "admin and billing manager",
    withArticle: "an admin and billing manager",
    plural: "admins and billing managers",
    description: "An admin who also sees credits. Can't change roles.",
    flags: { is_admin: true, is_billing_manager: true },
  },
];

// The org owner is never selectable here: ownership is handed over separately, so
// the owner role has no entry in the ladder above.

const ORG_ROLE_BY_VALUE = new Map<OrgRole, OrgRoleDefinition>(
  ORG_ROLES.map((role) => [role.value, role]),
);

export const ORG_ROLE_OPTIONS = ORG_ROLES.map((role) => ({
  value: role.value,
  label: role.label,
}));

export function flagsToRole(flags: OrgRoleFlags): OrgRole {
  if (flags.is_admin && flags.is_billing_manager) return "admin_billing";
  if (flags.is_admin) return "admin";
  if (flags.is_billing_manager) return "billing_manager";
  return "member";
}

export function roleToFlags(role: OrgRole): OrgRoleFlags {
  return getRole(role).flags;
}

export function roleLabel(role: OrgRole): string {
  return getRole(role).label;
}

export function getRole(role: OrgRole): OrgRoleDefinition {
  const def = ORG_ROLE_BY_VALUE.get(role);
  if (!def) throw new Error(`Unknown org role: ${role}`);
  return def;
}
