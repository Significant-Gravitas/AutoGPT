import type { ComponentProps, ReactNode } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { Cancel01Icon } from "@hugeicons/core-free-icons";

interface Props {
  icon: ComponentProps<typeof Alert>["icon"];
  children: ReactNode;
  action: string;
  onAction: () => void;
  /** Read aloud on the ✕. */
  dismissLabel: string;
  onDismiss: () => void;
}

/** The yellow bar at the top of Home: one sentence, one button and a ✕. */
export function HomeBar({
  icon,
  children,
  action,
  onAction,
  dismissLabel,
  onDismiss,
}: Props) {
  return (
    <Alert variant="warning" icon={icon} aria-live="polite">
      <div className="flex flex-wrap items-center gap-3">
        <AlertDescription className="min-w-[12rem] flex-1 break-words">
          {children}
        </AlertDescription>
        <Button variant="primary" size="small" onClick={onAction}>
          {action}
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={onDismiss}
          aria-label={dismissLabel}
          title={dismissLabel}
          className="hover:border-orange/25 hover:bg-orange/25"
        >
          <Icon icon={Cancel01Icon} className="h-4 w-4" />
        </Button>
      </div>
    </Alert>
  );
}
