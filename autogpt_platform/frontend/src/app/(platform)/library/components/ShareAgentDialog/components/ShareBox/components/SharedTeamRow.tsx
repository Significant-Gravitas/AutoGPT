import type { ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { NamedRow, TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import type { Team } from "@/services/org-team/store";

const PRIVATE_TEAM = "A private team";

interface Props {
  /** Null for a private team the person can't see: it isn't named to them. */
  team: Team | null;
  detail: string;
  /** Greyed, for a team that no longer has the workflow. */
  isGone?: boolean;
  failure: string | null;
  /** What stands at its right: its level, or what can be done. */
  action: ReactNode;
  children?: ReactNode;
}

/** A team in the list of those that have the workflow. */
export function SharedTeamRow({
  team,
  detail,
  isGone = false,
  failure,
  action,
  children,
}: Props) {
  return (
    <li className="flex flex-col gap-2.5 py-2" data-testid="share-grant-row">
      <div className="flex min-h-10 items-center gap-3">
        <div
          role="group"
          aria-label={team?.name ?? PRIVATE_TEAM}
          aria-disabled={isGone || undefined}
          className="group min-w-0 flex-1"
        >
          <SharedTeamWords team={team} detail={detail} />
        </div>
        <div className="shrink-0">{action}</div>
      </div>
      {failure ? (
        <div className="pl-9">
          <Text variant="small" tone="error-strong" role="alert">
            {failure}
          </Text>
        </div>
      ) : null}
      {children}
    </li>
  );
}

/** The team and its grey line, without a name, square or size for a private
 *  team the person can't see. */
export function SharedTeamWords({
  team,
  detail,
}: Pick<Props, "team" | "detail">) {
  return team ? (
    <TeamRow team={team} detail={detail} />
  ) : (
    <NamedRow
      mark={<span className="size-6" />}
      name={PRIVATE_TEAM}
      detail={detail}
      isPrivate
    />
  );
}
