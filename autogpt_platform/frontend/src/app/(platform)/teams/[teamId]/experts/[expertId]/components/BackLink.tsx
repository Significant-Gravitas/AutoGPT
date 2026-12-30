import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import Link from "next/link";
import { useSearchParams } from "next/navigation";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { getTeamExpertsHref } from "@/services/experts/team-expert-href";

interface Props {
  team: TeamResponse | null;
  isInTeam: boolean;
}

/** Where the page was opened from. */
export function useWayBack(team: TeamResponse | null, isInTeam: boolean) {
  const isFromTeam = useSearchParams().get("from") === "team";
  return team !== null && (isFromTeam || !isInTeam)
    ? { team, href: getTeamExpertsHref(team.id) }
    : { team: null, href: "/experts" };
}

/** Back to where the page was opened from: the team's page says so in the
 *  link. Somebody from outside the team doesn't see it on Experts. */
export function BackLink({ team, isInTeam }: Props) {
  const labels = useExpertsLabels();
  const back = useWayBack(team, isInTeam);

  return (
    <Link
      href={back.href}
      className="group inline-flex items-center gap-1 text-foreground-tertiary hover:text-foreground-emphasis"
    >
      <Icon icon={ArrowLeft02Icon} size={14} />
      <Text variant="body" as="span" tone="inherit">
        Back to {back.team ? nameInSentence(back.team.name) : labels.name}
      </Text>
    </Link>
  );
}
