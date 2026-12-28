import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

import { TeamRow } from "./components/TeamRow";
import { teamColumns } from "./helpers";

interface Props {
  title: string;
  teams: TeamResponse[];
  showAdmins: boolean;
  joiningID: string | null;
  onJoin: (team: TeamResponse) => void;
}

export function TeamList({
  title,
  teams,
  showAdmins,
  joiningID,
  onJoin,
}: Props) {
  return (
    <section
      aria-label={title}
      className="overflow-hidden rounded-lg border border-separator bg-surface"
    >
      <div className="flex items-center justify-between bg-surface-muted px-4 py-2">
        <Text variant="small" weight="medium" tone="secondary" as="h2">
          {title}
        </Text>
        <Text variant="small" tone="muted" tabular>
          {teams.length}
        </Text>
      </div>
      <div
        aria-hidden
        className={cn(
          "hidden border-t border-separator px-4 py-2 md:grid",
          teamColumns(showAdmins),
        )}
      >
        {[
          "Team",
          "Access",
          "Members",
          "Workflows",
          ...(showAdmins ? ["Team admins"] : []),
          "You",
          "",
        ].map((label) => (
          <Text key={label} variant="small" tone="muted">
            {label}
          </Text>
        ))}
      </div>
      <ul>
        {teams.map((team) => (
          <TeamRow
            key={team.id}
            team={team}
            showAdmins={showAdmins}
            isJoining={joiningID === team.id}
            onJoin={onJoin}
          />
        ))}
      </ul>
    </section>
  );
}
