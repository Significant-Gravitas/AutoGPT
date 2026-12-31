import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Expert } from "@/app/api/__generated__/models/expert";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  expert: Pick<
    Expert,
    "name" | "setup_status" | "setup_failures" | "source_template_id"
  >;
  isRetrying: boolean;
  /** Why it can't be set up again: a team's expert is hired anew for it. */
  offReason: string | null;
  /** Left out for someone who may not. */
  onRetry?: () => void;
}

export function SetupStatus({
  expert,
  isRetrying,
  offReason,
  onRetry,
}: Props) {
  if (expert.setup_status === "installing") {
    return (
      <div
        role="status"
        className="mx-4 mb-3 rounded-lg bg-info-surface px-3 py-2 text-sky-foreground ring-1 ring-sky/30 ring-inset"
      >
        <Text variant="body" tone="inherit">
          Setting up {expert.name}&apos;s skills and workflows…
        </Text>
      </div>
    );
  }
  if (expert.setup_status !== "failed") return null;
  const failures = expert.setup_failures ?? [];
  return (
    <div
      role="alert"
      className="mx-4 mb-3 flex items-center justify-between gap-2 rounded-lg bg-warning-surface px-3 py-2 ring-1 ring-warning-border ring-inset"
    >
      <Text variant="body" tone="warning">
        {failures.length
          ? `Couldn't install: ${failures.join(", ")}`
          : "Setup didn't finish"}
      </Text>
      {expert.source_template_id && onRetry ? (
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="secondary"
            size="small"
            loading={isRetrying}
            disabled={offReason !== null}
            onClick={onRetry}
          >
            Retry setup
          </Button>
        </ReadOnlyReasonTooltip>
      ) : null}
    </div>
  );
}
