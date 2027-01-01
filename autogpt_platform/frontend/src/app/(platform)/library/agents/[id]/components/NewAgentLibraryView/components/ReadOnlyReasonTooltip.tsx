import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";

interface Props {
  // Why the action is off while the organization is read-only; null when it
  // isn't, and the action renders as it is.
  reason: string | null;
  // Where the action takes the width of what holds it.
  isWide?: boolean;
  children: React.ReactElement;
}

// A disabled control takes no pointer events, so the reason it is off shows
// on hovering or focusing a wrapper around it.
export function ReadOnlyReasonTooltip({
  reason,
  isWide = false,
  children,
}: Props) {
  if (!reason) return children;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span
          tabIndex={0}
          className={isWide ? "flex flex-1" : "flex"}
          data-testid="read-only-reason"
        >
          {children}
        </span>
      </TooltipTrigger>
      <TooltipContent>{reason}</TooltipContent>
    </Tooltip>
  );
}
