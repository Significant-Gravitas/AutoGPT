import { useOrgTeamStore } from "@/services/org-team/store";
import { vi } from "vitest";

const CLOSED = useOrgTeamStore.getInitialState();
const ORGANIZATIONS_FLAG = "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS";

/** Turns organizations on for the account, with its own place open. */
export function turnOnOrganizations() {
  vi.stubEnv(ORGANIZATIONS_FLAG, "true");
}

/** Opens a company, Acme, with its teams loaded. Undo with `leaveCompany`. */
export function openCompany() {
  turnOnOrganizations();
  useOrgTeamStore.setState({
    activeOrgID: "org-acme",
    activeTeamID: null,
    orgs: [
      {
        id: "org-acme",
        name: "Acme",
        slug: "acme",
        avatarUrl: null,
        isPersonal: false,
        memberCount: 12,
      },
    ],
    isLoaded: true,
  });
}

export function leaveCompany() {
  vi.stubEnv(ORGANIZATIONS_FLAG, undefined);
  useOrgTeamStore.setState(CLOSED);
}
