import type { ReactNode } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { TeamRow, NamedRow } from "@/components/molecules/TeamRow/TeamRow";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import type { Team } from "@/services/org-team/store";

interface Props {
  teamId: string;
  /** Null for a private team the person can't see. */
  team: Team | null;
  detail: string;
  level: string;
  isDisabled: boolean;
  hasFailed: boolean;
  onStop: () => void;
  children?: ReactNode;
}

/** A team that has the workflow, and what it may do with it. */
export function SharedTeamRow({
  teamId,
  team,
  detail,
  level,
  isDisabled,
  hasFailed,
  onStop,
  children,
}: Props) {
  const name = team?.name ?? "A team";
  return (
    <li className="flex flex-col gap-2.5 py-2" data-testid="share-grant-row">
      <div className="flex min-h-10 items-center gap-3">
        {team ? (
          <TeamRow team={team} detail={detail} />
        ) : (
          <NamedRow
            mark={<TeamTile teamId={teamId} name={name} isDefault={false} />}
            name={name}
            detail={detail}
          />
        )}
        <div className="flex shrink-0 items-center gap-1 max-md:flex-col max-md:items-end">
          <Text variant="small" tone="muted" className="px-2">
            {level}
          </Text>
          <Button
            variant="ghost"
            size="row"
            tone="secondary"
            disabled={isDisabled}
            aria-label={`Stop sharing with ${name}`}
            onClick={onStop}
          >
            Stop sharing
          </Button>
        </div>
      </div>
      {hasFailed ? (
        <Text
          variant="small"
          tone="error-strong"
          role="alert"
          className="pl-9"
        >
          We couldn&apos;t stop sharing. Try again.
        </Text>
      ) : null}
      {children}
    </li>
  );
}
