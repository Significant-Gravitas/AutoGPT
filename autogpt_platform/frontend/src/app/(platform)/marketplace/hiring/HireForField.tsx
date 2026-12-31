import { useGetV2ListWorkspaceMembers } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { okData } from "@/app/api/helpers";
import {
  MultiSelector,
  MultiSelectorContent,
  MultiSelectorInput,
  MultiSelectorItem,
  MultiSelectorList,
  MultiSelectorTrigger,
} from "@/components/molecules/MultiSelect/MultiSelect";
import {
  formatTeamSize,
  nameInSentence,
} from "@/components/molecules/TeamRow/helpers";
import { NamedRow, TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import { JUST_YOU } from "@/services/experts/hire-target";
import { whoManages } from "@/services/experts/team-managers";
import type { Org } from "@/services/org-team/store";
import { describeChip } from "./HireChip";
import { OwnPicture } from "./OwnPicture";
import { type HireFor, isFree, isUnanswered } from "./useHireFor";
import type { HiringTeam } from "./useHiringTeams";

interface Props {
  expertName: string;
  company: Org;
  hireFor: HireFor;
  /** In a panel or a drawer of its own, the list doesn't fold away. */
  alwaysOpen?: boolean;
}

/** Who an expert is hired for: one field over a list with tick boxes. */
export function HireForField({
  expertName,
  company,
  hireFor,
  alwaysOpen,
}: Props) {
  const { hiringTeams, isYours } = hireFor;
  const free = hiringTeams.filter(isFree);
  const taken = hiringTeams.filter((option) => !isFree(option));

  const justYou = (
    <MultiSelectorItem
      key={JUST_YOU}
      value={JUST_YOU}
      searchText="Just you"
      disabled={isYours}
    >
      <NamedRow
        mark={<OwnPicture size="row" />}
        name="Just you"
        detail={isYours ? `${expertName} is already yours.` : ""}
      />
    </MultiSelectorItem>
  );

  function renderTeam(option: HiringTeam) {
    // One that hasn't answered can't be ticked, but it can be taken off.
    const isStuck =
      isUnanswered(option) && hireFor.pickedIDs.includes(option.team.id);
    return (
      <MultiSelectorItem
        key={option.team.id}
        value={option.team.id}
        searchText={option.team.name}
        disabled={!isFree(option) && !isStuck}
        isDimmed={isStuck}
      >
        <HiringTeamRow
          expertName={expertName}
          company={company}
          option={option}
        />
      </MultiSelectorItem>
    );
  }

  return (
    <MultiSelector
      variant="field"
      label="Hire for"
      alwaysOpen={alwaysOpen}
      values={hireFor.pickedIDs}
      onValuesChange={hireFor.pick}
      describeValue={(id) => describeChip(id, hiringTeams)}
    >
      <MultiSelectorTrigger>
        <MultiSelectorInput placeholder="Search your teams" />
      </MultiSelectorTrigger>
      <MultiSelectorContent>
        <MultiSelectorList
          label="Your teams"
          emptyText={(typed) => `No team of yours matches “${typed}”.`}
        >
          {isYours ? null : justYou}
          {free.map(renderTeam)}
          {isYours ? justYou : null}
          {taken.map(renderTeam)}
        </MultiSelectorList>
      </MultiSelectorContent>
    </MultiSelector>
  );
}

interface RowProps {
  expertName: string;
  company: Org;
  option: HiringTeam;
}

// Asks who manages the team itself, so only an open list asks.
function HiringTeamRow({ expertName, company, option }: RowProps) {
  const { team, mayHire, hasExpert, isLoading, isFailed } = option;
  const { data: members } = useGetV2ListWorkspaceMembers(company.id, team.id, {
    query: {
      enabled: !mayHire && !hasExpert && !isLoading && !isFailed,
      select: okData,
    },
  });

  function getDetail() {
    if (isFailed) return "Couldn't check this team.";
    if (hasExpert)
      return `${expertName} is already ${nameInSentence(team.name)}'s.`;
    const managers = mayHire || !members ? null : whoManages(team, members);
    return managers ?? formatTeamSize(team, company.name);
  }

  return <TeamRow team={team} detail={getDetail()} />;
}
