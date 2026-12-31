import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";

interface Props {
  // Why the action is off while the organization is read-only; null when it
  // isn't, and the action renders as it is.
  reason: string | null;
  children: React.ReactElement;
}

// A disabled control takes no pointer events, so the reason it is off shows
// on hovering or focusing a wrapper around it, which also greys an icon button.
export function ReadOnlyReasonTooltip({ reason, children }: Props) {
  if (!reason) return children;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          tabIndex={0}
          className="flex opacity-40"
          data-testid="read-only-reason"
        >
          {children}
        </span>
      </TooltipTrigger>
      <TooltipContent>{reason}</TooltipContent>
    </Tooltip>
  );
}
