import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import { fitsButton } from "../CustomerSetups/names";

/** Where a setup goes: one of theirs, a new one that staff name, or with an
 * empty name the one they create. */
export type Destination =
  | { kind: "theirs"; organization: OrganizationOption }
  | { kind: "new"; name: string };

export function toDestinationTerms(destination: Destination) {
  if (destination.kind === "theirs") {
    return {
      organization_id: destination.organization.id,
      organization_name: null,
    };
  }
  const name = destination.name.trim();
  return {
    organization_id: null,
    organization_name: name || null,
    // Staff were asked, so the server needn't ask whether one of theirs is
    // meant.
    create_another: name !== "",
  };
}

export function describeDestination(destination: Destination) {
  if (destination.kind === "theirs") {
    const { name } = destination.organization;
    return fitsButton(name) ? `Give it to ${name}` : "Give it to this one";
  }
  const name = destination.name.trim();
  if (!name) return "Leave it to them";
  return fitsButton(name) ? `Create ${name}` : "Create this one";
}
