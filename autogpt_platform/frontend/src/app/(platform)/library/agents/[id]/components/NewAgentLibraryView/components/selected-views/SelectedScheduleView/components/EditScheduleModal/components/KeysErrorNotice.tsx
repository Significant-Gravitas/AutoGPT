import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";

interface Props {
  text: string;
  isRetrying?: boolean;
  /** Without it the notice offers no retry. */
  onRetry?: () => void;
}

export function KeysErrorNotice({ text, isRetrying = false, onRetry }: Props) {
  return (
    <Alert variant="warning" aria-live="polite">
      <AlertDescription>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <Text variant="body">{text}</Text>
          {onRetry ? (
            <Button
              variant="secondary"
              size="small"
              loading={isRetrying}
              disabled={isRetrying}
              onClick={onRetry}
            >
              Try again
            </Button>
          ) : null}
        </div>
      </AlertDescription>
    </Alert>
  );
}
