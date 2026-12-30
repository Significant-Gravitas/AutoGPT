import { useOrgTeamStore } from "@/services/org-team/store";

const CLOSED = useOrgTeamStore.getInitialState();

/** Opens a company, Acme, with its teams loaded. Undo with `leaveCompany`. */
export function openCompany() {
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
  useOrgTeamStore.setState(CLOSED);
}
