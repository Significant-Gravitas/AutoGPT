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
  /** The filter that is on, when it only finds the reader's own experts. */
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

  if (ownOnlyFilter) {
    return (
      <section aria-label={`${team.name} experts`}>
        <SectionHeading
          title={heading}
          sentence={`“${ownOnlyFilter}” looks at your own experts only.`}
        />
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
      ? `Hire one and everyone in ${teamName} ${permissions.can_chat ? "can use" : "will see"} it.`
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

      {isError && !permissions ? (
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
      ) : null}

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

  function whoSees() {
    if (permissions?.can_chat) return `Everyone in ${teamName} can use these.`;
    const sees = `Everyone in ${teamName} sees these.`;
    // A card has room to say it itself.
    return isRows && section.experts.length > 0
      ? `${sees} Chat with a team's expert is not ready yet.`
      : sees;
  }
}
