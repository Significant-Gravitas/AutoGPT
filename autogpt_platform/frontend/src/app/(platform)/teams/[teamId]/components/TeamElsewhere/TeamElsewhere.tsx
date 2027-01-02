import { ArrowRight02Icon, Building03Icon } from "@hugeicons/core-free-icons";
import { type ReactNode, useState } from "react";

import {
  ClosedDoor,
  ClosedDoorSkeleton,
} from "@/app/(platform)/components/ClosedDoor/ClosedDoor";
import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { useSwitchPlace } from "@/components/layout/Navbar/components/OrganizationSwitcher/useSwitchPlace";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { ImpersonationState } from "@/lib/impersonation";
import type { Org } from "@/services/org-team/store";

import { OwnPlaceTeams } from "../../../components/OwnPlaceTeams/OwnPlaceTeams";
import { switchAndOpenLabel } from "../../helpers";
import { useFindTeam } from "./useFindTeam";

interface Props {
  teamID: string;
  /** What was opened in the team, after its own address. */
  within?: string;
  /** What shows when none of their other organizations has the team. */
  otherwise?: ReactNode;
}

/** A team's address opened where the team isn't: in the person's own place, or
 *  in another organization. */
export function TeamElsewhere({
  teamID,
  within = "",
  otherwise = <OwnPlaceTeams />,
}: Props) {
  const { found, isLooking, hasFailed, retry } = useFindTeam(teamID);
  if (isLooking) return <Looking />;
  if (hasFailed) {
    return (
      <main className="mx-auto w-full max-w-[1180px] px-4 py-6 sm:px-8 md:px-12">
        <OrganizationTabTitle page="All teams" otherwise="Teams" />
        <ErrorCard
          context="team"
          responseError={{ message: "We couldn't load this team." }}
          onRetry={retry}
        />
      </main>
    );
  }
  if (!found) return otherwise;
  return <FoundTeam team={found.team} org={found.org} within={within} />;
}

interface FoundTeamProps {
  team: TeamResponse;
  org: Org;
  within: string;
}

function FoundTeam({ team, org, within }: FoundTeamProps) {
  const { user } = useAuth();
  // Staff acting as somebody else are signed in as themselves.
  const email = ImpersonationState.get() ? null : user?.email;
  const { active, isInOrganization } = useOrganizationPlaces();
  const { switchToOrganization } = useSwitchPlace();
  const [isOpening, setIsOpening] = useState(false);
  const place =
    isInOrganization && active ? active.name : "your personal account";

  async function handleSwitch() {
    setIsOpening(true);
    await switchToOrganization(org, `/teams/${team.id}${within}`);
    setIsOpening(false);
  }

  return (
    <>
      <OrganizationTabTitle page="All teams" otherwise="Teams" />
      <ClosedDoor
        icon={Building03Icon}
        title={`${team.name} is a team in ${org.name}`}
        sentence={`You're in ${place}, so it can't open here.`}
        action={
          <Button
            loading={isOpening}
            className="max-w-full max-md:h-auto max-md:min-h-12 max-md:whitespace-normal"
            rightIcon={
              <Icon
                icon={ArrowRight02Icon}
                size={18}
                className="ml-1 shrink-0"
              />
            }
            onClick={() => void handleSwitch()}
          >
            {switchAndOpenLabel(org.name, team.name)}
          </Button>
        }
        foot={
          <>
            <Text
              variant="small"
              tone="secondary"
              className="min-w-0 break-words"
            >
              {email
                ? `Signed in as ${email}, in ${place}.`
                : `You're in ${place}.`}
            </Text>
            <Link href="/home" variant="secondary">
              Go to Home
            </Link>
          </>
        }
      />
    </>
  );
}

function Looking() {
  return (
    <>
      <OrganizationTabTitle page="All teams" otherwise="Teams" />
      <ClosedDoorSkeleton label="Looking for the team" />
    </>
  );
}
