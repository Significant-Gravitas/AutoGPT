import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import type { Expert } from "@/app/api/__generated__/models/expert";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { SetupStatus } from "./ExpertTeamCard/components/SetupStatus";

interface Props {
  expert: Expert;
  isRetryingSetup: boolean;
  onRetrySetup: () => void;
  isResuming: boolean;
  /** Why nothing can be started again. */
  offReason: string | null;
  onResume: () => void;
}

/** What stands between an expert and its work, each with its way out. */
export function ExpertNotices({
  expert,
  isRetryingSetup,
  onRetrySetup,
  isResuming,
  offReason,
  onResume,
}: Props) {
  return (
    <>
      <SetupStatus
        expert={expert}
        isRetrying={isRetryingSetup}
        // Setting up hires one's own expert again, which needs no plan.
        offReason={null}
        onRetry={onRetrySetup}
      />
      {expert.schedules_paused_at ? (
        <div className="mx-4 mb-3 flex items-center justify-between gap-2 rounded-lg bg-warning-surface px-3 py-2 ring-1 ring-warning-border ring-inset">
          <Text variant="body" tone="warning">
            Schedules paused
          </Text>
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              variant="secondary"
              size="small"
              loading={isResuming}
              disabled={offReason !== null}
              onClick={onResume}
            >
              Resume schedules
            </Button>
          </ReadOnlyReasonTooltip>
        </div>
      ) : null}
    </>
  );
}
