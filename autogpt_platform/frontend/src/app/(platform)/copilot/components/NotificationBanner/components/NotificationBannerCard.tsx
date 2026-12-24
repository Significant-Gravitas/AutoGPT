import { Button } from "@/components/atoms/Button/Button";
import { createIconComponent, Icon } from "@/components/atoms/Icon/Icon";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { BellRingIcon, Cancel01Icon } from "@hugeicons/core-free-icons";

// Alert's `icon` prop takes a component, not icon data.
const BellRing = createIconComponent(BellRingIcon);

interface Props {
  onTurnOn?: () => void;
  onDismiss?: () => void;
}

export function NotificationBannerCard({ onTurnOn, onDismiss }: Props) {
  return (
    <Alert variant="warning" icon={BellRing} aria-live="polite">
      <div className="flex flex-wrap items-center gap-3">
        <AlertDescription className="min-w-[12rem] flex-1">
          Get a notification when Otto or your experts finish, even when you
          switch tabs.
        </AlertDescription>
        <Button variant="primary" size="small" onClick={onTurnOn}>
          Turn on notifications
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={onDismiss}
          aria-label="Dismiss"
          title="Dismiss"
          className="hover:border-orange/25 hover:bg-orange/25"
        >
          <Icon icon={Cancel01Icon} className="h-4 w-4" />
        </Button>
      </div>
    </Alert>
  );
}
