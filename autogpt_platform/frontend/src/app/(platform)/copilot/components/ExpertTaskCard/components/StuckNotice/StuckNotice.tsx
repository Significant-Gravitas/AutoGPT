import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  Alert02Icon,
  ArrowReloadHorizontalIcon,
} from "@hugeicons/core-free-icons";

interface Props {
  reason?: string | null;
  /** Who is asked to try again: the button has them pick the task back up. */
  expertName: string;
  onRetry?: () => void;
  /** The ask to try again is on its way: the button waits, and a second
   *  press asks nothing. */
  isRetrying?: boolean;
}

export function StuckNotice({
  reason,
  expertName,
  onRetry,
  isRetrying = false,
}: Props) {
  return (
    <div
      data-testid="expert-task-stuck"
      className="flex flex-col gap-2 rounded-xl bg-error-surface px-3.5 py-3"
    >
      <div className="flex items-center gap-2" aria-hidden="true">
        <Icon icon={Alert02Icon} size={16} tone="error" />
        <Text as="span" variant="body" weight="medium" tone="error-strong">
          Stuck
        </Text>
      </div>
      {reason ? (
        <Text variant="body" tone="body" className="break-words">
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
