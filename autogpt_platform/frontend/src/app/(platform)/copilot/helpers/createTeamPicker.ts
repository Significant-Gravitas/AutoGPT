import type { BuilderTenantScope } from "@/services/org-team/builder";

// A new chat's team picker shows unless something else decides where the
// chat goes: an expert's own chat, or a link that names an organization or
// team (its scope replaces whatever the picker holds).
export function canPickCreateTeam(
  expertId: string | null | undefined,
  linkScope: BuilderTenantScope | null,
): boolean {
  return !expertId && linkScope === null;
}
