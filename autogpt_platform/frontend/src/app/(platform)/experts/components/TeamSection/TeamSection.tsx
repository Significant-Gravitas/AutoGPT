import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  nameInSentence,
  startSentence,
} from "@/components/molecules/TeamRow/helpers";
import { MARKETPLACE_EXPERTS_HREF } from "@/lib/constants";
import type { Org, Team } from "@/services/org-team/store";
import { SECTION_INSET_CLASS } from "../../helpers";
import { ExpertRowSkeleton } from "../ExpertRow/ExpertRowSkeleton";
import { ExpertList, SectionHeading } from "../ExpertsSection";
import { ExpertTeamCardSkeleton } from "../ExpertTeamCardSkeleton";
import { PlanLinkButton } from "../PlanLinkButton";
import { whoManages } from "@/services/experts/team-managers";
import { TeamExpertItem } from "./TeamExpertItem";
import { TeamSwitch } from "./TeamSwitch";
import type { TeamSectionState } from "./useTeamSection";

interface Props {
  company: Org;
  team: Team;
  section: TeamSectionState;
  /** The team's experts left after the page's search and filter. */
  visibleExperts: TeamExpert[];
  isReadOnly: boolean;
  isRows: boolean;
  /** The expert whose Soul stands beside the page. */
  openSoulID: string | null;
  onEditSoul: (expert: TeamExpert) => void;
  /** A search or a filter is on. */
  isNarrowed: boolean;
  /** That filter, when it only finds the reader's own experts. */
  ownOnlyFilter: string | null;
}

/** The experts of one team, picked in the heading. */
export function TeamSection({
  company,
  team,
  section,
  visibleExperts,
  isReadOnly,
  isRows,
  openSoulID,
  onEditSoul,
  isNarrowed,
  ownOnlyFilter,
}: Props) {
  const { permissions, isLoading, isError } = section;
  const isReader = permissions !== null && !permissions.can_manage;
  const { data: members } = useGetV2ListWorkspaceMembers(company.id, team.id, {
    query: { enabled: isReader && !team.isDefault, select: okData },
  });
  const managers = isReader && members ? whoManages(team, members) : null;
  const teamName = nameInSentence(team.name);
  const Placeholder = isRows ? ExpertRowSkeleton : ExpertTeamCardSkeleton;

  const heading = (
    <span className="flex min-w-0 items-center gap-2">
      <TeamSwitch
        company={company}
        teams={section.teams}
        team={team}
        onPick={section.pick}
      />
      experts
    </span>
  );

  const failure =
    isError && !permissions ? (
      <div
        role="alert"
        className={`flex items-center gap-3 ${SECTION_INSET_CLASS}`}
      >
        <Text variant="body" tone="muted">
          Couldn&apos;t load {teamName}&apos;s experts.
        </Text>
        <Button variant="secondary" size="small" onClick={section.retry}>
          Try again
        </Button>
      </div>
    ) : null;

  const narrowedLine = isNarrowed ? describeNarrowed() : null;
  if (narrowedLine) {
    return (
      <section
        aria-label={`${team.name} experts`}
        className="flex flex-col gap-4"
      >
        <SectionHeading title={heading} sentence={narrowedLine} />
        {failure}
      </section>
    );
  }

  // Nobody can be hired for everyone yet.
  const isNothingHere =
    team.isDefault && permissions !== null && section.experts.length === 0;

  const canHire = permissions?.can_manage && !team.isDefault;
  const emptyLine = team.isDefault
    ? `An expert for everyone at ${company.name} is not possible yet.`
    : canHire
      ? `Hire one and everyone in ${teamName} will see it.`
      : managers;

  return (
    <section
      aria-label={`${team.name} experts`}
      className="flex flex-col gap-4"
    >
      <SectionHeading
        title={heading}
        count={permissions && !isNothingHere ? visibleExperts.length : null}
        sentence={isNothingHere ? undefined : whoSees()}
      />

      {isLoading ? (
        <ExpertList isRows={isRows}>
          {[0, 1, 2].map((index) => (
            <Placeholder key={index} />
          ))}
        </ExpertList>
      ) : null}

      {failure}

      {permissions && visibleExperts.length > 0 ? (
        <ExpertList isRows={isRows}>
          {visibleExperts.map((expert) => (
            <TeamExpertItem
              key={expert.id}
              expert={expert}
              team={team}
              permissions={permissions}
              isReadOnly={isReadOnly}
              isRow={isRows}
              isSoulOpen={openSoulID === expert.id}
              onEditSoul={onEditSoul}
            />
          ))}
        </ExpertList>
      ) : null}

      {permissions && section.experts.length === 0 ? (
        <div className="flex flex-col items-center gap-2 rounded-2xl border border-dashed border-border-strong bg-surface p-8 text-center">
          <Text variant="large" weight="medium" tone="primary">
            {startSentence(teamName)} has no experts yet
          </Text>
          {emptyLine ? (
            <Text variant="body" tone="secondary" className="max-w-prose">
              {emptyLine}
            </Text>
          ) : null}
          {canHire ? (
            <PlanLinkButton
              href={MARKETPLACE_EXPERTS_HREF}
              variant="secondary"
              isReadOnly={isReadOnly}
              onClick={section.chooseHire}
            >
              Hire expert
            </PlanLinkButton>
          ) : null}
        </div>
      ) : managers ? (
        <div className={SECTION_INSET_CLASS}>
          <Text variant="small" tone="muted">
            {managers}
          </Text>
        </div>
      ) : null}
    </section>
  );

  // Why nobody stands here. The heading stays: it leads to the other teams.
  function describeNarrowed() {
    if (permissions && section.experts.length === 0) {
      return `${startSentence(teamName)} has no experts yet.`;
    }
    if (ownOnlyFilter) {
      return `“${ownOnlyFilter}” looks at your own experts only.`;
    }
    if (!permissions || visibleExperts.length > 0) return null;
    const whose = teamName === team.name ? teamName : "this team";
    return `None of ${whose}'s experts match that search or filter.`;
  }

  function whoSees() {
    const sees = `Everyone in ${teamName} sees these.`;
    // A card has room to say it itself.
    return isRows && section.experts.length > 0
      ? `${sees} Chat with a team's expert is not ready yet.`
      : sees;
  }
}
