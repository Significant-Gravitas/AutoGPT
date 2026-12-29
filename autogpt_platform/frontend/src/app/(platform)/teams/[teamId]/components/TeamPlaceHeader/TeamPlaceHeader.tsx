import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import NextLink from "next/link";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

import { describeTeamPlace } from "../../helpers";

interface Props {
  team: TeamResponse;
  orgName: string;
  // Opens the settings, for people who can change the team.
  onEdit: (() => void) | null;
}

export function TeamPlaceHeader({ team, orgName, onEdit }: Props) {
  const about = describeTeamPlace(team, orgName);

  return (
    <header className="flex flex-col gap-3">
      <NextLink
        href="/teams"
        className="inline-flex items-center gap-1.5 self-start rounded-sm text-foreground-secondary hover:underline focus-visible:ring-1 focus-visible:ring-focus focus-visible:outline-none"
      >
        <Icon icon={ArrowLeft02Icon} size={14} />
        <Text as="span" variant="body-sm" tone="inherit">
          All teams
        </Text>
      </NextLink>
      <div className="flex min-w-0 items-start gap-3">
        <TeamTile
          teamId={team.id}
          name={team.name}
          isDefault={team.is_default}
          size="large"
        />
        <div className="flex min-w-0 flex-col gap-0.5">
          <Text variant="h3" as="h1" className="line-clamp-3 break-words">
            {team.name}
          </Text>
          {about ? (
            <Text variant="body" tone="secondary" className="break-words">
              {about}
            </Text>
          ) : onEdit ? (
            <Button
              variant="link"
              size="inline"
              tone="secondary"
              className="self-start"
              onClick={onEdit}
            >
              Say what it&apos;s for
            </Button>
          ) : null}
        </div>
      </div>
    </header>
  );
}
