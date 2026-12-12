import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { AlertCircleIcon } from "@hugeicons/core-free-icons";

interface Props {
  /** What failed to load, as the card names it. */
  context?: string;
  onRetry?: () => void;
  className?: string;
}

/** The task card when the task could not be loaded: one line and a way to
 *  try again. The server's own words stay out of the chat. */
export function ExpertTaskCardError({
  context = "this task",
  onRetry,
  className,
}: Props) {
  return (
    <div
      role="alert"
      data-testid="expert-task-card-error"
      className={cn(
        "flex w-full max-w-xl flex-wrap items-center gap-3 rounded-2xl bg-surface p-4 smooth-shadow-ring-sm",
        className,
      )}
    >
      <Icon icon={AlertCircleIcon} size={18} tone="error" aria-hidden="true" />
      <Text variant="body-md" tone="primary" className="min-w-0 flex-1">
        {`Couldn't load ${context}.`}
      </Text>
      {onRetry ? (
        <Button variant="secondary" size="small" onClick={onRetry}>
          Try again
        </Button>
      ) : null}
    </div>
  );
}
