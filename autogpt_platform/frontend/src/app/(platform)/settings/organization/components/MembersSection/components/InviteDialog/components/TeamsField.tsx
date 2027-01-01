import {
  ArrowRight01Icon,
  SquareLock02Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";

const MOST_PILLS = 8;

interface Props {
  teams: TeamResponse[];
  chosenIds: string[];
  onToggle: (teamId: string) => void;
  onChoose: () => void;
  disabled: boolean;
}

export function TeamsField({
  teams,
  chosenIds,
  onToggle,
  onChoose,
  disabled,
}: Props) {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-baseline gap-x-2">
        <Text variant="body" as="span" weight="medium">
          Add to teams
        </Text>
        <Text variant="small" as="span" tone="muted">
          Optional. Everyone joins General.
        </Text>
      </div>
      {teams.length > MOST_PILLS ? (
        <button
          type="button"
          disabled={disabled}
          onClick={onChoose}
          className="flex h-11 items-center gap-3 rounded-xl border border-border-base px-4 text-left focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
        >
          <Text variant="body" as="span" className="shrink-0">
            Choose teams
          </Text>
          <Text
            variant="body"
            as="span"
            tone="muted"
            className="min-w-0 flex-1 truncate"
          >
            {teams
              .filter((team) => chosenIds.includes(team.id))
              .map((team) => team.name)
              .join(", ")}
          </Text>
          <Icon icon={ArrowRight01Icon} size={16} tone="secondary" />
        </button>
      ) : (
        <div
          role="group"
          aria-label="Add to teams"
          className="flex flex-wrap gap-2"
        >
          {teams.map((team) => (
            <TeamPill
              key={team.id}
              team={team}
              isChosen={chosenIds.includes(team.id)}
              onToggle={() => onToggle(team.id)}
              disabled={disabled}
            />
          ))}
        </div>
      )}
    </div>
  );
}

interface PillProps {
  team: TeamResponse;
  isChosen: boolean;
  onToggle: () => void;
  disabled: boolean;
}

function TeamPill({ team, isChosen, onToggle, disabled }: PillProps) {
  const isPrivate = team.join_policy !== "OPEN";
  return (
    <button
      type="button"
      aria-pressed={isChosen}
      disabled={disabled}
      onClick={onToggle}
      className={cn(
        "inline-flex h-8 max-w-full items-center gap-1.5 rounded-pill border px-3 transition-colors focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none",
        isChosen
          ? "border-action"
          : "border-border-base hover:border-border-strong",
      )}
    >
      {isChosen ? <Icon icon={Tick02Icon} size={14} /> : null}
      {isPrivate ? (
        <>
          <Icon icon={SquareLock02Icon} size={14} tone="secondary" />
          <span className="sr-only">Private</span>
        </>
      ) : null}
      <Text variant="small" as="span" weight="medium" className="truncate">
        {team.name}
      </Text>
    </button>
  );
}
