import type { OrgSpend } from "@/app/api/__generated__/models/orgSpend";
import type { TeamSpend } from "@/app/api/__generated__/models/teamSpend";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Text } from "@/components/atoms/Text/Text";

import { formatSpend, personLabel, teamLabel } from "../../helpers";

interface Props {
  spend: OrgSpend;
}

// Each team's total, then, unless the reader sees only their own spend, the
// people whose work it was.
export function SpendTable({ spend }: Props) {
  const byPerson = spend.view !== "own";
  return (
    <div className="overflow-x-auto rounded-large border border-border-base">
      <table className="w-full text-left" aria-label="Spend by team">
        <thead className="border-b border-separator bg-surface-muted">
          <tr>
            <HeaderCell>{byPerson ? "Team and person" : "Team"}</HeaderCell>
            <HeaderCell end>
              {spend.view === "own" ? "Your spend" : "Spend"}
            </HeaderCell>
            <HeaderCell end>Charges</HeaderCell>
          </tr>
        </thead>
        <tbody>
          {spend.teams.map((team) => (
            <TeamRows
              key={team.team_id ?? "org-home"}
              team={team}
              byPerson={byPerson}
            />
          ))}
        </tbody>
      </table>
    </div>
  );
}

function HeaderCell({
  children,
  end = false,
}: {
  children: string;
  end?: boolean;
}) {
  return (
    <th scope="col" className={end ? "px-3 py-2 text-right" : "px-3 py-2"}>
      <Text variant="small" weight="medium" tone="secondary" as="span">
        {children}
      </Text>
    </th>
  );
}

function TeamRows({ team, byPerson }: { team: TeamSpend; byPerson: boolean }) {
  return (
    <>
      <tr
        className="border-b border-separator last:border-0"
        data-testid="team-spend-row"
      >
        <td className="px-3 py-2">
          <div className="flex flex-wrap items-center gap-2">
            {team.team_id ? (
              <Badge variant="info" size="small">
                {teamLabel(team)}
              </Badge>
            ) : (
              <Text variant="body" weight="medium" as="span">
                {teamLabel(team)}
              </Text>
            )}
            {byPerson && !team.includes_everyone ? (
              <Text variant="small" tone="muted" as="span">
                Your charges only
              </Text>
            ) : null}
          </div>
        </td>
        <AmountCell value={formatSpend(team.total_spent)} strong />
        <AmountCell value={String(team.transaction_count)} />
      </tr>
      {byPerson
        ? team.people.map((person) => (
            <tr
              key={person.user_id ?? "no-one"}
              className="border-b border-separator last:border-0"
              data-testid="person-spend-row"
            >
              <td className="py-2 pr-3 pl-8">
                <Text variant="body" as="span">
                  {personLabel(person)}
                </Text>
              </td>
              <AmountCell value={formatSpend(person.total_spent)} />
              <AmountCell value={String(person.transaction_count)} />
            </tr>
          ))
        : null}
    </>
  );
}

function AmountCell({
  value,
  strong = false,
}: {
  value: string;
  strong?: boolean;
}) {
  return (
    <td className="px-3 py-2 text-right">
      <Text
        variant="body"
        weight={strong ? "medium" : "normal"}
        tone={strong ? undefined : "secondary"}
        tabular
        as="span"
      >
        {value}
      </Text>
    </td>
  );
}
