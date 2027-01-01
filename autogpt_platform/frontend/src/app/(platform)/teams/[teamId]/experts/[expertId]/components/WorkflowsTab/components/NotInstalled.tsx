import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useTeamExpertActions } from "@/services/experts/useTeamExpertActions";

interface Props {
  expert: TeamExpert;
  canManage: boolean;
  offReason: string | null;
}

/** What the expert should have come with and didn't. The server names workflows
 *  and routines alike, so the words don't say which. */
export function NotInstalled({ expert, canManage, offReason }: Props) {
  const { retrySetup, isRetryingSetup } = useTeamExpertActions(expert);
  if (expert.setup_status !== "failed") return null;
  const missing = expert.setup_failures ?? [];

  return (
    <div
      role="alert"
      className="flex items-center justify-between gap-3 rounded-2xl bg-warning-surface px-4 py-2.5 ring-1 ring-warning-border ring-inset"
    >
      <Text variant="body" tone="warning" className="min-w-0 break-words">
        {missing.length > 0
          ? `Some of what ${expert.name} comes with could not be installed: ${missing.join(", ")}.`
          : `Setting up ${expert.name} didn't finish.`}
      </Text>
      {canManage && expert.source_template_id ? (
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="secondary"
            size="small"
            loading={isRetryingSetup}
            disabled={offReason !== null}
            onClick={retrySetup}
          >
            Try again
          </Button>
        </ReadOnlyReasonTooltip>
      ) : null}
    </div>
  );
}
