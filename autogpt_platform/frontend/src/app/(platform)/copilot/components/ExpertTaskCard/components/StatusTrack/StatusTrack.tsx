import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { TRACK_STAGES, trackIndex, type ExpertTaskStatus } from "../../helpers";

interface Props {
  status: ExpertTaskStatus;
}

const CURRENT_BAR: Partial<Record<ExpertTaskStatus, string>> = {
  working: "bg-info",
  needs_you: "bg-warning",
};

/** Asked, Working, Your call, Done: filled up to the current stage. The
 *  card says the same in words for screen readers, so this is decoration. */
export function StatusTrack({ status }: Props) {
  const current = trackIndex(status) ?? -1;

  return (
    <div
      aria-hidden="true"
      data-testid="expert-task-track"
      className="grid grid-cols-4 gap-1.5"
    >
      {TRACK_STAGES.map((stage, index) => {
        const isCurrent = index === current;
        const isPast = index < current;
        return (
          <div
            key={stage}
            data-state={isCurrent ? "current" : isPast ? "past" : "next"}
            className="flex min-w-0 flex-col gap-1.5"
          >
            <span
              className={cn(
                "h-1 rounded-pill transition-colors duration-slow ease-out motion-reduce:transition-none",
                isCurrent
                  ? (CURRENT_BAR[status] ?? "bg-action")
                  : isPast
                    ? "bg-action"
                    : "bg-surface-active",
              )}
            />
            <Text
              as="span"
              variant="small"
              weight={isCurrent ? "medium" : "normal"}
              tone={isCurrent ? "primary" : isPast ? "secondary" : "muted"}
              className="truncate"
            >
              {stage}
            </Text>
          </div>
        );
      })}
    </div>
  );
}
