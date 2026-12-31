import { ViewOffSlashIcon } from "@hugeicons/core-free-icons";

import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { getTeamExpertsHref } from "@/services/experts/team-expert-href";
import { nameManagers } from "@/services/experts/team-managers";

import { describeOutside } from "../helpers";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  /** The company's owner and admins may, from outside too. */
  canStop: boolean;
}

/** Why there is no more to see for somebody who isn't in the team. */
export function NotInTeamBox({ expert, team, canStop }: Props) {
  const { data: members } = useGetV2ListWorkspaceMembers(
    expert.organization_id,
    team.id,
    { query: { enabled: canStop, select: okData } },
  );
  const { title, detail } = describeOutside({
    name: expert.name,
    teamName: team.name,
    isPaused: expert.paused_at !== null,
    canStop,
    managers: members ? nameManagers(members) : null,
  });

  return (
    <section className="flex max-w-[46rem] items-start gap-3 rounded-2xl border border-border-base bg-surface p-4">
      <Icon
        icon={ViewOffSlashIcon}
        size={18}
        tone="secondary"
        className="mt-0.5 shrink-0"
      />
      <div className="flex flex-col gap-1">
        <Text variant="body" weight="medium" tone="primary">
          {title}
        </Text>
        {detail ? (
          <Text variant="small" tone="secondary">
            {detail}
          </Text>
        ) : (
          <Link href={getTeamExpertsHref(team.id)} variant="secondary">
            Open {nameInSentence(team.name)}
          </Link>
        )}
      </div>
    </section>
  );
}
