"use client";

import { TeamExpertDialogs } from "@/app/(platform)/experts/components/TeamSection/TeamExpertDialogs";
import { TeamExpertMenu } from "@/app/(platform)/experts/components/TeamSection/TeamExpertMenu";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamExpertPermissions } from "@/app/api/__generated__/models/teamExpertPermissions";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Text } from "@/components/atoms/Text/Text";
import { getExpertTopicHex } from "@/components/molecules/ExpertAvatar/colors";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { KnownPicturesOnly } from "@/providers/known-pictures/known-pictures";
import { getExpertTitle } from "@/services/experts/expert-role-label";
import { useTeamExpertActions } from "@/services/experts/useTeamExpertActions";
import { useTeamExperts } from "@/services/experts/useTeamExperts";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { isPrivate, teamInSentence } from "../../../../helpers";
import { LoadFailed, RowList } from "../../TeamChatsTab/components/RowList";
import { expertsHeading } from "../../TeamExpertsTab/helpers";

interface Props {
  orgID: string;
  team: TeamResponse;
  // Whom to ask to be added to a private team.
  askFor: string;
}

/** The team's experts, for the organization's owner and admins outside the
 *  team: they pause and fire them, and nothing more. */
export function ExpertsLookedAt({ orgID, team, askFor }: Props) {
  const { experts, permissions, isClosed, isError, retry } = useTeamExperts(
    orgID,
    team.id,
  );
  const { offReason } = useOrgWork(orgID);
  const heading = expertsHeading(team.name);
  const teamName = teamInSentence(team.name);
  const whose = teamInSentence(team.name, "the team");

  if (isClosed) return null;
  if (isError && !experts) {
    return (
      <LoadFailed
        message={`Couldn't load ${whose}'s experts.`}
        onRetry={retry}
      />
    );
  }
  if (!experts?.length || !permissions?.can_stop) return null;

  return (
    <KnownPicturesOnly>
      <section aria-label={heading} className="flex flex-col gap-3">
        <div className="flex items-baseline gap-2">
          <Text variant="small" weight="medium" tone="secondary" as="h2">
            {heading}
          </Text>
          <Text as="span" variant="small" tone="muted" tabular>
            {experts.length}
          </Text>
        </div>
        <RowList>
          {experts.map((expert) => (
            <ExpertRow
              key={expert.id}
              expert={expert}
              team={team}
              permissions={permissions}
              offReason={offReason}
            />
          ))}
        </RowList>
        <Text variant="small" tone="muted" className="mx-1">
          You&apos;re not in {teamName}, so you can pause or fire its experts
          and nothing more. To create or hire one,{" "}
          {isPrivate(team) ? `ask ${askFor} to add you` : `join ${teamName}`}.
        </Text>
      </section>
    </KnownPicturesOnly>
  );
}

interface ExpertRowProps {
  expert: TeamExpert;
  team: TeamResponse;
  permissions: TeamExpertPermissions;
  offReason: string | null;
}

function ExpertRow({ expert, team, permissions, offReason }: ExpertRowProps) {
  const actions = useTeamExpertActions(expert);
  const title = getExpertTitle(expert.job_title, expert.role);

  return (
    <li aria-label={expert.name} className="flex items-center gap-3 px-4 py-3">
      <ExpertAvatar
        name={expert.name}
        avatarUrl={expert.avatar_url}
        backgroundColor={getExpertTopicHex({
          avatarUrl: expert.avatar_url,
          categories: expert.categories,
          role: expert.role,
        })}
        size={36}
        frame="outline"
      />
      <span className="flex min-w-0 flex-1 flex-col">
        <Text as="span" variant="body" weight="medium" className="truncate">
          {expert.name}
        </Text>
        <span className="flex min-w-0 gap-1">
          {title ? (
            <Text
              as="span"
              variant="small"
              tone="secondary"
              className="truncate"
            >
              {title}
            </Text>
          ) : null}
          {expert.paused_at ? (
            <Text
              as="span"
              variant="small"
              weight="medium"
              tone="warning-strong"
              className="shrink-0"
            >
              {title ? "· " : null}Paused
            </Text>
          ) : null}
        </span>
      </span>
      <TeamExpertMenu
        name={expert.name}
        isPaused={expert.paused_at !== null}
        permissions={permissions}
        actions={actions}
        offReason={offReason}
        isQuiet
      />
      <TeamExpertDialogs
        expert={expert}
        team={{ name: team.name, memberCount: team.member_count }}
        permissions={permissions}
        actions={actions}
      />
    </li>
  );
}
