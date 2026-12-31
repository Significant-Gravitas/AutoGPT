import { ArrowRight02Icon, Building03Icon } from "@hugeicons/core-free-icons";
import { type ReactNode, useState } from "react";

import { OrganizationTabTitle } from "@/app/(platform)/components/OrganizationTabTitle/OrganizationTabTitle";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { useOrganizationPlaces } from "@/components/layout/Navbar/components/OrganizationSwitcher/useOrganizationPlaces";
import { useSwitchPlace } from "@/components/layout/Navbar/components/OrganizationSwitcher/useSwitchPlace";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useAuth } from "@/lib/auth/hooks/useAuth";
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

const MAIN_CLASS =
  "mx-auto flex w-full max-w-[30rem] flex-col items-center gap-5 px-4 py-10 text-center md:pt-24";

interface FoundTeamProps {
  team: TeamResponse;
  org: Org;
  within: string;
}

function FoundTeam({ team, org, within }: FoundTeamProps) {
  const { user } = useAuth();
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
    <main className={MAIN_CLASS}>
      <OrganizationTabTitle page="All teams" otherwise="Teams" />
      <span className="flex size-12 items-center justify-center rounded-2xl border border-border-base bg-surface shadow-sm">
        <Icon icon={Building03Icon} size={22} tone="secondary" />
      </span>
      <div className="flex w-full flex-col gap-1.5">
        <Text variant="h4" as="h1" className="text-balance break-words">
          {team.name} is a team in {org.name}
        </Text>
        <Text variant="body" tone="secondary" className="text-pretty">
          You&apos;re in {place}, so it can&apos;t open here.
        </Text>
      </div>
      <Button
        loading={isOpening}
        className="max-w-full max-md:h-auto max-md:min-h-12 max-md:whitespace-normal"
        rightIcon={
          <Icon icon={ArrowRight02Icon} size={18} className="ml-1 shrink-0" />
        }
        onClick={() => void handleSwitch()}
      >
        {switchAndOpenLabel(org.name, team.name)}
      </Button>
      <div className="flex w-full flex-wrap items-baseline justify-center gap-x-2 gap-y-1 border-t border-separator pt-4">
        <Text variant="small" tone="secondary" className="min-w-0 break-words">
          {user?.email
            ? `Signed in as ${user.email}, in ${place}.`
            : `You're in ${place}.`}
        </Text>
        <Link href="/home" variant="secondary">
          Go to Home
        </Link>
      </div>
    </main>
  );
}

function Looking() {
  return (
    <main
      className={MAIN_CLASS}
      role="status"
      aria-label="Looking for the team"
    >
      <OrganizationTabTitle page="All teams" otherwise="Teams" />
      <Skeleton className="size-12 rounded-2xl" />
      <div className="flex w-full flex-col items-center gap-2">
        <Skeleton className="h-6 w-56" />
        <Skeleton className="h-4 w-72 max-w-full" />
      </div>
    </main>
  );
}
