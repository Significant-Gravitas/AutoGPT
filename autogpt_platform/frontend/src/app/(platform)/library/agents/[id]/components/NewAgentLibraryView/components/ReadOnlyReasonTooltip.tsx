import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { cn } from "@/lib/utils";

interface Props {
  // Why the action is off while the organization is read-only; null when it
  // isn't, and the action renders as it is.
  reason: string | null;
  children: React.ReactElement;
  // The frame's own layout, for an action that fills its row.
  className?: string;
}

// A disabled control takes no pointer events, so the reason it is off shows
// on hovering or focusing a wrapper around it.
export function ReadOnlyReasonTooltip({ reason, children, className }: Props) {
  if (!reason) return children;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          tabIndex={0}
          className={cn("flex", className)}
          data-testid="read-only-reason"
        >
          {children}
        </span>
      </TooltipTrigger>
      <TooltipContent>{reason}</TooltipContent>
    </Tooltip>
  );
}
