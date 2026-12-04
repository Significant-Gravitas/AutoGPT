import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { cn } from "@/lib/utils";

interface Props {
  /** Why it did not load, as the request reported it. */
  message?: string;
  status?: number;
  /** What failed to load, as the card names it. */
  context?: string;
  onRetry?: () => void;
  className?: string;
}

/** The task card when the task could not be loaded, with a way to try again. */
export function ExpertTaskCardError({
  message,
  status,
  context = "this task",
  onRetry,
  className,
}: Props) {
  return (
    <div
      data-testid="expert-task-card-error"
      className={cn("w-full max-w-xl", className)}
    >
      <ErrorCard
        context={context}
        httpError={{ status, message }}
        onRetry={onRetry}
      />
    </div>
  );
}
