import { ArrowLeft02Icon, Settings01Icon } from "@hugeicons/core-free-icons";
import NextLink from "next/link";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

import { useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { describeTeamPlace } from "../../helpers";

interface Props {
  team: TeamResponse;
  orgName: string;
  canChange: boolean;
}

export function TeamPlaceHeader({ team, orgName, canChange }: Props) {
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
      <div className="flex items-start justify-between gap-3">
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
            ) : null}
          </div>
        </div>
        {canChange ? <TeamSettingsButton /> : null}
      </div>
    </header>
  );
}

const SETTINGS_HREF = "/settings/organization?tab=teams";

/** With its words on a computer, a round gear on a phone. */
function TeamSettingsButton() {
  const breakpoint = useBreakpoint();
  const isPhone = breakpoint === "base" || breakpoint === "sm";
  return isPhone ? (
    <Button
      as="NextLink"
      href={SETTINGS_HREF}
      variant="icon"
      size="icon-sm"
      aria-label="Team settings"
      leadingIcon={Settings01Icon}
      className="shrink-0"
    />
  ) : (
    <Button
      as="NextLink"
      href={SETTINGS_HREF}
      variant="secondary"
      size="small"
      leadingIcon={Settings01Icon}
      className="shrink-0"
    >
      Team settings
    </Button>
  );
}
