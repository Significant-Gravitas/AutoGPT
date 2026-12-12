import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ArrowReloadHorizontalIcon } from "@hugeicons/core-free-icons";

interface Props {
  reason?: string | null;
  /** Who is asked to try again: the button has them pick the task back up. */
  expertName: string;
  onRetry?: () => void;
  /** The ask to try again is on its way: the button waits, and a second
   *  press asks nothing. */
  isRetrying?: boolean;
}

/** What went wrong, in the error tone on the words alone, and a way to try
 *  again. The header's mark says Stuck. */
export function StuckNotice({
  reason,
  expertName,
  onRetry,
  isRetrying = false,
}: Props) {
  if (!reason && !onRetry) return null;
  return (
    <div data-testid="expert-task-stuck" className="flex flex-col gap-2">
      {reason ? (
        <Text variant="body" tone="error" className="break-words">
          {reason}
        </Text>
      ) : null}
      {onRetry ? (
        <div>
          <Button
            variant="secondary"
            size="small"
            leadingIcon={ArrowReloadHorizontalIcon}
            loading={isRetrying}
            aria-busy={isRetrying || undefined}
            onClick={onRetry}
          >
            Ask {expertName} to try again
          </Button>
        </div>
      ) : null}
    </div>
  );
}
