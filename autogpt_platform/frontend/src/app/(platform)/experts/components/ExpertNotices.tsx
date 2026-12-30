import type { Expert } from "@/app/api/__generated__/models/expert";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { SetupStatus } from "./ExpertTeamCard/components/SetupStatus";

interface Props {
  expert: Expert;
  isRetryingSetup: boolean;
  onRetrySetup: () => void;
  isResuming: boolean;
  /** The company's plan has ended: nothing can be started again. */
  isReadOnly: boolean;
  onResume: () => void;
}

/** What stands between an expert and its work, each with its way out. */
export function ExpertNotices({
  expert,
  isRetryingSetup,
  onRetrySetup,
  isResuming,
  isReadOnly,
  onResume,
}: Props) {
  return (
    <>
      <SetupStatus
        expert={expert}
        isRetrying={isRetryingSetup}
        isReadOnly={isReadOnly}
        onRetry={onRetrySetup}
      />
      {expert.schedules_paused_at ? (
        <div className="mx-4 mb-3 flex items-center justify-between gap-2 rounded-lg bg-warning-surface px-3 py-2 ring-1 ring-warning-border ring-inset">
          <Text variant="body" tone="warning">
            Schedules paused
          </Text>
          <Button
            variant="secondary"
            size="small"
            loading={isResuming}
            disabled={isReadOnly}
            onClick={onResume}
          >
            Resume schedules
          </Button>
        </div>
      ) : null}
    </>
  );
}
