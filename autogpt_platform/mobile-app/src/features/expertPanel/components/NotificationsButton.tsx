import { Notification01Icon, NotificationOff01Icon } from "@hugeicons/core-free-icons";

import { IconButton } from "@/components/IconButton";
import type { ToastState } from "@/components/useToast";

import { useExpertNotifications } from "../useExpertNotifications";

interface Props {
  expertID: string;
  expertName: string;
  isOpen: boolean;
  onToast: (toast: ToastState) => void;
}

/** The bell that turns this expert's notifications on and off. */
export function NotificationsButton(props: Props) {
  const { enabled, isSaving, toggle } = useExpertNotifications(props);
  if (enabled === undefined) return null;

  return (
    <IconButton
      icon={enabled ? Notification01Icon : NotificationOff01Icon}
      label={`Notifications from ${props.expertName}`}
      isOn={enabled}
      disabled={isSaving}
      onPress={toggle}
      variant="floating"
    />
  );
}
