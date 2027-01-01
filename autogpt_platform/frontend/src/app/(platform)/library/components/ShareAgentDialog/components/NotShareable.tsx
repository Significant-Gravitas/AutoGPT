import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { getTeamInitial } from "@/components/atoms/TeamTile/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { PlainNote } from "./PlainNote";

interface EveryonesProps {
  organizationName: string;
  /** Whether teams it was shared with before are listed above. */
  hasShares: boolean;
}

/** A workflow of the organization itself: everybody in it has it already. */
export function EveryonesWorkflow({
  organizationName,
  hasShares,
}: EveryonesProps) {
  return (
    <div className="flex items-start gap-3 rounded-2xl border border-border-base p-3">
      <span
        aria-hidden
        className="inline-flex size-10 shrink-0 items-center justify-center rounded-md bg-surface-inverse"
      >
        <Text as="span" variant="large" weight="semibold" tone="inverse">
          {getTeamInitial(organizationName)}
        </Text>
      </span>
      <div className="min-w-0 flex-1">
        <Text variant="body" weight="medium" className="break-words">
          Everyone at {organizationName} can already use this.
        </Text>
        <Text variant="small" tone="muted" className="break-words">
          It belongs to all of {organizationName}, not to one team.
          {hasShares
            ? " You can still stop sharing with the teams above."
            : null}
        </Text>
      </div>
    </div>
  );
}

interface MarketplacesProps {
  /** Whether a team keeps it, rather than the person. */
  isTeams: boolean;
  /** Its name, if the person may see that team. */
  teamName: string | null;
  /** Left out where they can't. */
  onDuplicate?: () => void;
  /** Why it is off, if it is. */
  offReason: string | null;
}

/** An entry for somebody else's workflow, which only its maker could share. */
export function MarketplacesWorkflow({
  isTeams,
  teamName,
  onDuplicate,
  offReason,
}: MarketplacesProps) {
  const whose = !isTeams ? "your own" : teamName ? `${teamName}'s` : "a team's";
  const forWhom = isTeams ? "another of your teams" : "one of your teams";

  return (
    <div className="flex flex-col gap-5">
      <Text variant="small" tone="muted">
        From the Marketplace
      </Text>
      <PlainNote>
        It&apos;s {whose} copy of a Marketplace workflow, so it can&apos;t be
        shared.
        {onDuplicate
          ? ` To give ${forWhom} its own copy, duplicate it. A duplicate doesn't get updates from the Marketplace.`
          : null}
      </PlainNote>
      {onDuplicate ? (
        <div className="self-end max-md:w-full">
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              variant="secondary"
              size="small"
              disabled={offReason !== null}
              onClick={onDuplicate}
              className="max-md:w-full"
            >
              Duplicate workflow
            </Button>
          </ReadOnlyReasonTooltip>
        </div>
      ) : null}
    </div>
  );
}
