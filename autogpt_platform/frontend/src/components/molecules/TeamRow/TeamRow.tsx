import { SquareLock01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

import { isPrivateTeam, type RowTeam } from "./helpers";

interface TeamRowProps {
  team: RowTeam;
  /** The grey line: `formatTeamSize`, and what this list adds to it. */
  detail: string;
}

/** One team in a list: its square, its name, a padlock if it's private, and a
 *  grey line. To press it, put it in a `TeamChoice`. */
export function TeamRow({ team, detail }: TeamRowProps) {
  return (
    <NamedRow
      mark={
        <TeamTile
          teamId={team.id}
          name={team.name}
          isDefault={team.isDefault}
        />
      }
      name={team.name}
      detail={detail}
      isPrivate={isPrivateTeam(team)}
    />
  );
}

interface NamedRowProps {
  mark: ReactNode;
  name: string;
  detail: string;
  isPrivate?: boolean;
}

/** A row in a list of teams that isn't a team, such as the person alone. */
export function NamedRow({
  mark,
  name,
  detail,
  isPrivate = false,
}: NamedRowProps) {
  return (
    <span className="flex min-w-0 flex-1 items-center gap-3">
      <span className="flex shrink-0 group-aria-disabled:opacity-50 group-data-dimmed:opacity-50">
        {mark}
      </span>
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="group-aria-disabled:opacity-50 group-data-dimmed:opacity-50">
          <Text
            as="span"
            variant="body"
            weight="medium"
            tone="primary"
            className="break-words"
          >
            <bdi>{name}</bdi>
          </Text>
        </span>
        {detail && (
          <Text
            as="span"
            variant="small"
            tone="secondary"
            className="flex min-w-0 items-start gap-1"
          >
            {isPrivate && (
              <Icon
                icon={SquareLock01Icon}
                size={12}
                data-slot="team-private-mark"
                className="mt-0.5 shrink-0"
              />
            )}
            <span className="min-w-0 break-words">{detail}</span>
          </Text>
        )}
      </span>
    </span>
  );
}
