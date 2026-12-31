import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  team: TeamResponse;
  orgName: string;
  // Who does, for somebody who may not manage the team's experts.
  managed: string | null;
}

const BOX = "rounded-2xl border border-dashed border-border-strong";

export function NoExperts({ team, orgName, managed }: Props) {
  if (team.is_default)
    return (
      <div className={`${BOX} px-4 py-5`}>
        <Text variant="body" tone="secondary">
          {team.name} has no experts yet. An expert for everyone at {orgName} is
          not possible yet.
        </Text>
      </div>
    );
  return (
    <div className={`${BOX} flex flex-col items-center gap-4 px-6 py-10`}>
      <TeamTile
        teamId={team.id}
        name={team.name}
        isDefault={false}
        size="large"
      />
      <div className="flex max-w-80 flex-col gap-1 text-center">
        <Text variant="large" as="h2" weight="medium" className="break-words">
          {team.name} has no experts yet
        </Text>
        {managed ? (
          <Text variant="body" tone="secondary">
            {managed}
          </Text>
        ) : null}
      </div>
    </div>
  );
}
