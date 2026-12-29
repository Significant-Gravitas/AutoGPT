import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import type { PersonSpend } from "@/app/api/__generated__/models/personSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";

export function teamKey(team: TeamSpend) {
  return team.team_id ?? "company-wide";
}

export function personKey(person: PersonSpend) {
  return person.user_id ?? "nobody";
}

// The teams whose spend the viewer sees whole. Someone who manages teams is
// also sent their own use elsewhere, which belongs on their side.
export function wholeTeams(spend: OrgSpend) {
  return spend.teams.filter((team) => team.includes_everyone);
}

export function sumOf(rows: { total_spent: number }[]) {
  return rows.reduce((sum, row) => sum + row.total_spent, 0);
}

// The teams one person's work was in, with what it used there.
export function teamsOf(
  teams: TeamSpend[],
  isThem: (person: PersonSpend) => boolean,
) {
  return teams
    .flatMap((team) =>
      team.people
        .filter(isThem)
        .map(({ total_spent }) => ({ team, total_spent })),
    )
    .sort((one, other) => other.total_spent - one.total_spent);
}
