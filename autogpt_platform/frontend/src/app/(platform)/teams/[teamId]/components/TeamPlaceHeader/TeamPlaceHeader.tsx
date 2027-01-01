import {
  ArrowLeft02Icon,
  Settings01Icon,
  SquareLock01Icon,
} from "@hugeicons/core-free-icons";
import NextLink from "next/link";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

import { useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { isPrivate } from "../../../helpers";
import { countTeamPlace, describeTeamPlace } from "../../helpers";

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
            ) : !team.is_member && isPrivate(team) ? (
              <div className="flex min-w-0 items-start gap-1.5">
                <Icon
                  icon={SquareLock01Icon}
                  size={14}
                  tone="secondary"
                  className="mt-1 shrink-0"
                />
                <DottedLine parts={countTeamPlace(team)} />
              </div>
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
        {onEdit ? <TeamSettingsButton onClick={onEdit} /> : null}
      </div>
    </header>
  );
}

/** Parts with a dot between two on one line, and none where the line wraps:
 *  each part's dot stands in a margin that is cut off at a line's start. */
function DottedLine({ parts }: { parts: string[] }) {
  return (
    <div className="min-w-0 overflow-hidden">
      <Text
        variant="body"
        tone="secondary"
        className="-ml-3 flex flex-wrap whitespace-nowrap"
      >
        {parts.map((part, index) => (
          <span key={part} className="flex">
            {index > 0 ? <span className="sr-only">, </span> : null}
            <span aria-hidden className="w-3 text-center">
              ·
            </span>
            <span>{part}</span>
          </span>
        ))}
      </Text>
    </div>
  );
}

/** With its words on a computer, a round gear on a phone. */
function TeamSettingsButton({ onClick }: { onClick: () => void }) {
  const breakpoint = useBreakpoint();
  const isPhone = breakpoint === "base" || breakpoint === "sm";
  return isPhone ? (
    <Button
      variant="icon"
      size="icon-sm"
      aria-label="Team settings"
      leadingIcon={Settings01Icon}
      className="shrink-0"
      onClick={onClick}
    />
  ) : (
    <Button
      variant="secondary"
      size="small"
      leadingIcon={Settings01Icon}
      className="shrink-0"
      onClick={onClick}
    >
      Team settings
    </Button>
  );
}
