import { SquareLock01Icon } from "@hugeicons/core-free-icons";

import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertLimitsUsed } from "@/app/api/__generated__/models/teamExpertLimitsUsed";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { ExpertCover } from "@/app/(platform)/experts/components/ExpertTeamCard/components/ExpertCover";
import { getExpertCover } from "@/app/(platform)/experts/helpers";
import { CategoryTag } from "@/app/(platform)/marketplace/components/CategoryChip/CategoryTag";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import { getCategoryHex } from "@/components/molecules/ExpertAvatar/colors";
import { ExpertIdentityDetails } from "@/components/molecules/ExpertIdentityDetails/ExpertIdentityDetails";
import {
  nameInSentence,
  startSentence,
} from "@/components/molecules/TeamRow/helpers";
import type { TeamExpertActions } from "@/services/experts/useTeamExpertActions";
import { getTeamExpertsHref } from "@/services/experts/team-expert-href";

import { HeaderActions } from "./HeaderActions";
import { TeamBudgetCard } from "./TeamBudgetCard";
import { TeamFace } from "./TeamFace";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  permissions: TeamExpertPermissions;
  /** Null when it isn't known. */
  limitsUsed: TeamExpertLimitsUsed | null;
  isSoulWaiting: boolean;
  onEditSoul: () => void;
  actions: TeamExpertActions;
}

/** As on a person's own expert's page, with whose expert it is under the name. */
export function TeamExpertHeader({
  expert,
  team,
  permissions,
  limitsUsed,
  isSoulWaiting,
  onEditSoul,
  actions,
}: Props) {
  const cover = getExpertCover(expert);
  const topic = expert.categories[0];
  const isInTeam = permissions.access !== "view";

  return (
    <header className="relative flex flex-col sm:grid sm:grid-cols-1">
      <div className="relative sm:col-start-1 sm:row-start-1 sm:flex sm:flex-col">
        <ExpertCover
          className="h-20 sm:h-auto sm:min-h-36 sm:flex-1"
          color={cover.color}
          art={cover.art}
        />
        {topic ? (
          <CategoryTag
            category={topic}
            size="medium"
            className="absolute top-3 right-3 h-7 px-2.5 text-body-sm leading-inherit sm:top-4 sm:right-auto sm:left-4"
          />
        ) : null}
      </div>

      <div className="flex flex-col gap-4 sm:row-start-2 sm:flex-row sm:items-center">
        <span className="relative z-raised -mt-12 ml-4 block shrink-0">
          <TeamFace
            expert={expert}
            teamName={team.name}
            canChange={permissions.can_manage}
          />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <ExpertIdentityDetails
              name={expert.name}
              role={expert.role}
              jobTitle={expert.job_title}
              size="page"
              nameAlign="baseline"
              areaColor={getCategoryHex(topic)}
            />
            {expert.paused_at ? <Badge variant="warning">Paused</Badge> : null}
          </div>
          <TeamMark team={team} />
        </div>
        <HeaderActions
          expert={expert}
          team={team}
          permissions={permissions}
          isSoulWaiting={isSoulWaiting}
          onEditSoul={onEditSoul}
          actions={actions}
        />
      </div>
      {isInTeam && expert.budgets ? (
        <TeamBudgetCard
          expert={expert}
          weekly={expert.budgets.weekly}
          used={limitsUsed?.weekly.used ?? null}
          color={cover.color}
          canManage={permissions.can_manage}
          onEdit={actions.openBudget}
        />
      ) : null}
    </header>
  );
}

function TeamMark({ team }: { team: TeamResponse }) {
  const isPrivate = !team.is_default && team.join_policy === "PRIVATE";
  return (
    <div className="mt-2 flex min-w-0 flex-wrap items-center gap-2">
      <TeamTile teamId={team.id} name={team.name} isDefault={team.is_default} />
      <span className="flex min-w-0 items-center gap-1">
        <Link href={getTeamExpertsHref(team.id)} variant="secondary">
          {startSentence(nameInSentence(team.name))}&apos;s expert
        </Link>
        {isPrivate ? (
          <Icon
            icon={SquareLock01Icon}
            size={14}
            tone="secondary"
            aria-label="Private team"
          />
        ) : null}
      </span>
      <Text as="span" variant="body" tone="muted">
        · {team.member_count} {team.member_count === 1 ? "member" : "members"}
      </Text>
    </div>
  );
}
