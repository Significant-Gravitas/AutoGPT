import {
  AlertCircleIcon,
  PauseIcon,
  UserQuestion01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

import { ExpertAttentionCard } from "@/app/(platform)/experts/[expertId]/components/ExpertNeedsYouSection/ExpertAttentionCard";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import { Text } from "@/components/atoms/Text/Text";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import { nameManagers } from "@/services/experts/team-managers";

import { describePause } from "../helpers";
import { useTeamNeeds } from "../useTeamNeeds";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  canManage: boolean;
}

const ICONS: Record<HomeTeamExpertAction["action"], IconSvgElement> = {
  resume: PauseIcon,
  approve_more: AlertCircleIcon,
  take_over: UserQuestion01Icon,
};

/** Over the tabs: what the expert waits for. Only somebody who manages it can
 *  do something about it; anyone else reads who can. */
export function NeedsYou({ expert, team, canManage }: Props) {
  const { needs } = useTeamNeeds(expert, canManage);
  if (!canManage) {
    return expert.paused_at ? <WhoCanResume expert={expert} /> : null;
  }
  if (needs.length === 0) return null;

  return (
    <section aria-label="Needs you" className="flex min-w-0 flex-col gap-2">
      {needs.map((item) => (
        <ExpertAttentionCard
          key={item.id}
          item={item}
          icon={item.team_expert ? ICONS[item.team_expert.action] : undefined}
          note={describeResume(item, expert.name, nameInSentence(team.name))}
          // What a team's expert needs has a button of its own.
          isProcessing={false}
          onDecision={() => undefined}
        />
      ))}
    </section>
  );
}

function WhoCanResume({ expert }: { expert: TeamExpert }) {
  const { data: members } = useGetV2ListWorkspaceMembers(
    expert.organization_id,
    expert.team_id,
    { query: { select: okData } },
  );
  return (
    <Text variant="body" tone="secondary">
      {describePause(expert.name, members ? nameManagers(members) : null)}
    </Text>
  );
}

// After a person's pause the question says it.
function describeResume(
  { team_expert }: HomeAttentionItem,
  name: string,
  teamName: string,
) {
  if (team_expert?.action !== "resume" || team_expert.paused_by_a_person) {
    return null;
  }
  return `Resume lets ${name} work again for everyone in ${teamName}, and the limits count from zero.`;
}
