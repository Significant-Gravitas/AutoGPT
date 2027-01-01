import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Text } from "@/components/atoms/Text/Text";
import { ExpertConnections } from "@/components/contextual/ExpertConnections/ExpertConnections";

interface Props {
  expert: TeamExpert;
  team: TeamResponse;
  orgName: string;
  canManage: boolean;
}

/** What the expert may use: the same piece as in the sheet that its dots open. */
export function ConnectionsTab({ expert, team, orgName, canManage }: Props) {
  const title = `What ${expert.name} can use`;
  return (
    <section aria-label={title} className="flex max-w-[46rem] flex-col gap-1">
      <Text
        as="h2"
        variant="body-md"
        weight="medium"
        tone="primary"
        className="px-1.5"
      >
        {title}
      </Text>
      <ExpertConnections
        orgID={expert.organization_id}
        orgName={orgName}
        team={team}
        expert={expert}
        canChoose={canManage}
        isOnPage
      />
    </section>
  );
}
