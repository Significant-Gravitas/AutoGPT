import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { cn } from "@/lib/utils";

interface Props {
  /** Why the task did not load, as the request reported it. */
  message?: string;
  status?: number;
  onRetry?: () => void;
  className?: string;
}

/** The task card when the task could not be loaded, with a way to try again. */
export function ExpertTaskCardError({
  message,
  status,
  onRetry,
  className,
}: Props) {
  return (
    <div
      data-testid="expert-task-card-error"
      className={cn("w-full max-w-xl", className)}
    >
      <ErrorCard
        context="this task"
        httpError={{ status, message }}
        onRetry={onRetry}
      />
    </div>
  );
}
