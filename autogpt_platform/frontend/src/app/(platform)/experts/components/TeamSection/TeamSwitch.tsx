import { useListTeamExperts } from "@/app/api/__generated__/endpoints/experts/experts";
import { okData } from "@/app/api/helpers";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import {
  formatTeamSize,
  isPrivateTeam,
} from "@/components/molecules/TeamRow/helpers";
import { TeamChoiceMenu } from "@/components/molecules/TeamRow/TeamChoiceMenu";
import { TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import type { Org, Team } from "@/services/org-team/store";
import { ArrowDown01Icon, SquareLock01Icon } from "@hugeicons/core-free-icons";
import { listNames } from "./helpers";

interface Props {
  company: Org;
  teams: Team[];
  team: Team;
  onPick: (teamID: string) => void;
}

/** The team's name in the section's heading, which opens the list of teams. */
export function TeamSwitch({ company, teams, team, onPick }: Props) {
  return (
    <TeamChoiceMenu
      label="Show experts for"
      selectedID={team.id}
      onSelect={onPick}
      choices={teams.map((choice) => ({
        id: choice.id,
        name: choice.name,
        row: <TeamWithExperts company={company} team={choice} />,
      }))}
      trigger={
        <button
          type="button"
          aria-label={`${team.name}. Show another team's experts`}
          className="group inline-flex max-w-56 min-w-0 items-center gap-1.5 rounded-pill border border-border-base bg-surface py-0.5 pr-2 pl-1 text-body-md font-medium text-foreground-strong shadow-sm transition-colors outline-none hover:bg-surface-muted focus-visible:ring-1 focus-visible:ring-focus"
        >
          <TeamTile
            teamId={team.id}
            name={team.name}
            isDefault={team.isDefault}
          />
          {isPrivateTeam(team) ? (
            <Icon icon={SquareLock01Icon} size={14} tone="secondary" />
          ) : null}
          <span dir="auto" className="min-w-0 truncate">
            {team.name}
          </span>
          <Icon
            icon={ArrowDown01Icon}
            size={14}
            tone="secondary"
            motion="transform"
            className="shrink-0 group-data-[state=open]:rotate-180"
          />
        </button>
      }
    />
  );
}

// Asks for the team's experts itself, so only an open list asks for them all.
function TeamWithExperts({ company, team }: { company: Org; team: Team }) {
  const { data: experts } = useListTeamExperts(company.id, team.id, {
    query: { select: (response) => okData(response)?.experts },
    request: getTenantRequestInit(company.id, null),
  });
  const names = experts
    ? listNames(experts.map(({ name }) => name)) || "No experts yet"
    : null;

  return (
    <TeamRow
      team={team}
      detail={[formatTeamSize(team, company.name), names]
        .filter(Boolean)
        .join(" · ")}
    />
  );
}
