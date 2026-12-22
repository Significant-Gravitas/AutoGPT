import type { OwnedOrganizationAccess } from "@/app/api/__generated__/models/ownedOrganizationAccess";

export function describeOwnedOrganizations(owned: OwnedOrganizationAccess[]) {
  const names = owned.filter((org) => org.enabled).map((org) => org.org_name);
  if (names.length === 0) return "They own no team organization that is on.";
  const which =
    names.length === 1
      ? "the team organization they own"
      : "the team organizations they own";
  return `This also turns off ${which}: ${names.join(", ")}. Organizations they only belong to stay on.`;
}
