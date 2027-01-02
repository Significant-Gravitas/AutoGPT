import {
  AlertCircleIcon,
  PauseIcon,
  UserQuestion01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

import { AttentionCardFrame } from "@/app/(platform)/experts/[expertId]/components/ExpertNeedsYouSection/AttentionCardFrame";
import { TeamExpertActions } from "@/app/(platform)/home/components/NeedsYou/components/TeamExpertActions";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { sayWhoPaused } from "@/services/experts/pause-words";
import { nameManagers } from "@/services/experts/team-managers";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { describePause, describeWaiting } from "../helpers";
import { listNeeds } from "../needs-you";
import { useTeamRoutines } from "../useTeamRoutines";

const ICONS: Record<HomeTeamExpertAction["action"], IconSvgElement> = {
  resume: PauseIcon,
  approve_more: AlertCircleIcon,
  take_over: UserQuestion01Icon,
};

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  canManage: boolean;
  limitsUsed: TeamExpertLimitsUsed | null;
  waitsForApproval: boolean;
  isFiring: boolean;
}

/** Over the tabs: what the expert waits for. Only somebody who manages it can
 *  do something about it; anyone else reads who can. That a routine needs somebody
 *  stands for them in its row and on the Overview. */
export function NeedsYou({ canManage, ...rest }: Props) {
  if (canManage) return <Cards {...rest} />;
  const isPaused = rest.expert.paused_at !== null;
  return isPaused || rest.waitsForApproval ? (
    <WhoCanHelp
      expert={rest.expert}
      describe={isPaused ? describePause : describeWaiting}
    />
  ) : null;
}

function Cards({
  expert,
  team,
  limitsUsed,
  waitsForApproval,
  isFiring,
}: Omit<Props, "canManage">) {
  const { offReason } = useOrgWork(expert.organization_id);
  const lacksSomeone = expert.needs_someone_responsible ?? false;
  const { routines, isMissing, isAsking, retry } = useTeamRoutines(
    expert,
    lacksSomeone,
  );
  const isUnnamed = lacksSomeone && isMissing;
  const needs = listNeeds({
    expert,
    teamName: team.name,
    limitsUsed,
    waitsForApproval,
    routines: (lacksSomeone && routines) || [],
  });
  if (needs.length === 0 && !isUnnamed) return null;

  return (
    <section aria-label="Needs you" className="flex min-w-0 flex-col gap-2">
      {needs.map((need) => (
        <AttentionCardFrame
          key={need.action.routine_id ?? need.action.action}
          icon={<NeedIcon action={need.action.action} />}
          title={need.title}
          isWaiting={need.isWaiting}
          actions={
            <TeamExpertActions
              item={need}
              expertName={expert.name}
              whoPausedIt={sayWhoPaused(expert.pause)}
              surface="expert_page"
              isBlocked={isFiring}
              action={need.action}
              offReason={offReason}
            />
          }
        >
          {need.sentence ? (
            <Text
              variant="small"
              as="span"
              tone="secondary"
              className="break-words"
            >
              {need.sentence}
            </Text>
          ) : null}
          {need.note ? (
            <Text
              variant="small"
              as="span"
              tone="muted"
              className="break-words"
            >
              {need.note}
            </Text>
          ) : null}
        </AttentionCardFrame>
      ))}
      {isUnnamed ? (
        <AttentionCardFrame
          icon={<NeedIcon action="take_over" />}
          title="A routine needs someone responsible"
          isWaiting
          actions={
            <Button
              variant="secondary"
              size="row"
              loading={isAsking}
              onClick={retry}
            >
              Try again
            </Button>
          }
        >
          <Text
            variant="small"
            as="span"
            tone="secondary"
            className="break-words"
          >
            Couldn&apos;t load {expert.name}&apos;s routines.
          </Text>
        </AttentionCardFrame>
      ) : null}
    </section>
  );
}

function NeedIcon({ action }: { action: HomeTeamExpertAction["action"] }) {
  return (
    <span className="inline-flex shrink-0 self-start pt-0.5">
      <Icon icon={ICONS[action]} size={18} tone="warning" aria-hidden="true" />
    </span>
  );
}

interface WhoCanHelpProps {
  expert: TeamExpert;
  describe: (name: string, managers: string | null) => string;
}

function WhoCanHelp({ expert, describe }: WhoCanHelpProps) {
  const { data: members } = useGetV2ListWorkspaceMembers(
    expert.organization_id,
    expert.team_id,
    { query: { select: okData } },
  );
  return (
    <Text variant="body" tone="secondary">
      {describe(expert.name, members ? nameManagers(members) : null)}
    </Text>
  );
}
