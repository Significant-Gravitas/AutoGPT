import { SquareLock02Icon, Tick02Icon } from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  teams: TeamResponse[];
  chosenIds: string[];
  onToggle: (teamId: string) => void;
  onDone: () => void;
}

export function TeamsStep({ teams, chosenIds, onToggle, onDone }: Props) {
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-1">
        <Text variant="small" tone="muted">
          Optional. Everyone joins General.
        </Text>
        <ul className="flex flex-col divide-y divide-separator">
          {teams.map((team) => {
            const isChosen = chosenIds.includes(team.id);
            return (
              <li key={team.id}>
                <label className="flex cursor-pointer items-center gap-3 py-2.5 has-focus-visible:ring-2 has-focus-visible:ring-focus">
                  <input
                    type="checkbox"
                    className="sr-only"
                    checked={isChosen}
                    onChange={() => onToggle(team.id)}
                  />
                  <TeamTile
                    teamId={team.id}
                    name={team.name}
                    isDefault={team.is_default}
                  />
                  <span className="flex min-w-0 flex-1 items-center gap-1.5">
                    <Text variant="body" as="span" className="truncate">
                      {team.name}
                    </Text>
                    {team.join_policy === "OPEN" ? null : (
                      <>
                        <Icon
                          icon={SquareLock02Icon}
                          size={14}
                          tone="secondary"
                        />
                        <span className="sr-only">Private</span>
                      </>
                    )}
                  </span>
                  <Text
                    variant="small"
                    as="span"
                    tone="muted"
                    className="shrink-0"
                  >
                    {team.member_count}{" "}
                    {team.member_count === 1 ? "member" : "members"}
                  </Text>
                  <span className="flex size-4 shrink-0 items-center">
                    {isChosen ? <Icon icon={Tick02Icon} size={16} /> : null}
                  </span>
                </label>
              </li>
            );
          })}
        </ul>
      </div>
      <Button className="w-full lg:ml-auto lg:w-auto" onClick={onDone}>
        Done
      </Button>
    </div>
  );
}
