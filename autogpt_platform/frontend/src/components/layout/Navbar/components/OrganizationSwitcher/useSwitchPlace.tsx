import { getV2ListOrganizationMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import {
  getLastUsedTeam,
  getTenantRequestInit,
} from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import {
  type Org,
  type Team,
  useOrgTeamStore,
} from "@/services/org-team/store";
import { useOrganizationNavigation } from "@/services/org-team/useOrganizationNavigation";
import { useRouter } from "next/navigation";
import { roleOf } from "./helpers";

// The pages every organization has, by the words that open one again.
const PAGES_EVERYWHERE: Record<string, string> = {
  "/library": "Open Workflows",
  "/artifacts": "Open Files",
  "/experts": "Open Experts",
  "/teams": "Open All teams",
};

/** Switches to a place from a list of them: its Home opens, and a message says
 *  where the person is and offers the page they left. */
export function useSwitchPlace() {
  const router = useRouter();
  const { openOrganization } = useOrganizationNavigation();

  function say(path: string, title: string, description: string) {
    const label = PAGES_EVERYWHERE[path];
    const message = toast({
      title,
      description,
      replaceKey: "place",
      action: label ? (
        <Button
          variant="secondary"
          size="xs"
          shape="sharp"
          onClick={() => {
            message.dismiss();
            router.push(path);
          }}
        >
          {label}
        </Button>
      ) : undefined,
    });
  }

  async function switchToOrganization(org: Org) {
    const { id, name } = org;
    const { pathname } = window.location;
    if (!(await openOrganization(id))) return;
    const [role, destination] = await Promise.all([
      readRole(id),
      readDestination(org),
    ]);
    say(
      pathname,
      `You're in ${name} now`,
      [
        role && `You're ${role} here.`,
        destination && `New work belongs to ${destination}.`,
      ]
        .filter(Boolean)
        .join(" "),
    );
  }

  async function switchToOwnPlace({ id }: Org) {
    const { pathname } = window.location;
    if (!(await openOrganization(id))) return;
    say(
      // It has no teams to open.
      pathname === "/teams" ? "" : pathname,
      "You're in your personal account now",
      "Only you see work here.",
    );
  }

  return { switchToOrganization, switchToOwnPlace };
}

// Where new work goes there: the team last picked, if the person is still in
// it, else the organization. Null when their teams couldn't be loaded, as
// nothing is saved until they are.
async function readDestination({ id, name }: Org) {
  const teamID = getLastUsedTeam(id);
  if (!teamID) return name;
  const teams = await whenTeamsLoad(id);
  if (teams.length === 0) return null;
  return teams.find((team) => team.id === teamID)?.name ?? name;
}

function whenTeamsLoad(orgID: string) {
  return new Promise<Team[]>((resolve) => {
    function check() {
      const { activeOrgID, isLoaded, teams } = useOrgTeamStore.getState();
      if (activeOrgID === orgID && !isLoaded) return;
      unsubscribe();
      resolve(activeOrgID === orgID ? teams : []);
    }
    const unsubscribe = useOrgTeamStore.subscribe(check);
    check();
  });
}

async function readRole(orgID: string) {
  const userID = useAuthStore.getState().user?.id;
  try {
    const members = okData(
      await getV2ListOrganizationMembers(
        orgID,
        getTenantRequestInit(orgID, null),
      ),
    );
    const member = members?.find(({ user_id }) => user_id === userID);
    return member ? roleOf(member) : null;
  } catch {
    return null;
  }
}
