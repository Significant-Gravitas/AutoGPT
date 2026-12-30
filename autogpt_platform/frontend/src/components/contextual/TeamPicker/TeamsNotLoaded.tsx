import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { cn } from "@/lib/utils";
import { useOrgTeamStore } from "@/services/org-team/store";

const MESSAGE = "We couldn't load your teams.";

interface Props {
  /** For a card with no room for the sentence: it is Try again's tooltip. */
  isCompact?: boolean;
  className?: string;
}

/** Why a screen that makes something can't save it yet. The screen's own
 *  button is off meanwhile. */
export function TeamsNotLoaded({ isCompact = false, className }: Props) {
  const retryTeams = useOrgTeamStore((state) => state.retryTeams);
  const tryAgain = (
    <Button
      type="button"
      variant="link"
      size={isCompact ? "inline-xs" : "inline"}
      aria-label={isCompact ? `${MESSAGE} Try again` : undefined}
      withTooltip={false}
      onClick={retryTeams}
    >
      Try again
    </Button>
  );

  if (isCompact) {
    return (
      <Tooltip>
        <TooltipTrigger asChild>{tryAgain}</TooltipTrigger>
        <TooltipContent>{MESSAGE}</TooltipContent>
      </Tooltip>
    );
  }
  return (
    <div
      role="status"
      className={cn("flex flex-wrap items-center gap-x-2 gap-y-1", className)}
    >
      <Text variant="body" tone="secondary">
        {MESSAGE}
      </Text>
      {tryAgain}
    </div>
  );
}
