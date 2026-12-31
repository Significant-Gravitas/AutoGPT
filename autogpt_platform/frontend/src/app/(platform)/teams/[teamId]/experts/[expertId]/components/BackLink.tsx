import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import Link from "next/link";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { useExpertsLabels } from "@/services/experts/experts-label";

import { getWayBack } from "../helpers";

interface Props {
  team: TeamResponse | null;
  isInTeam: boolean;
}

/** The way back, by its name. */
export function BackLink({ team, isInTeam }: Props) {
  const labels = useExpertsLabels();
  const back = getWayBack(team, isInTeam);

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
