import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import type { ToastState } from "@/components/useToast";
import {
  expertNotificationKeys,
  getExpertNotifications,
  setExpertNotifications,
  type ExpertNotificationSettings,
} from "@/lib/api/expertNotifications";

interface Args {
  expertID: string;
  expertName: string;
  isOpen: boolean;
  onToast: (toast: ToastState) => void;
}

/** The panel's bell for whether this expert's replies and requests notify you. */
export function useExpertNotifications({ expertID, expertName, isOpen, onToast }: Args) {
  const queryClient = useQueryClient();
  const key = expertNotificationKeys.settings(expertID);
  const settings = useQuery({
    queryKey: key,
    queryFn: () => getExpertNotifications(expertID),
    enabled: isOpen,
  });

  const toggle = useMutation({
    mutationFn: (enabled: boolean) => setExpertNotifications(expertID, enabled),
    async onMutate(enabled) {
      // A load already on its way would land after this and undo the switch.
      await queryClient.cancelQueries({ queryKey: key });
      const previous = queryClient.getQueryData<ExpertNotificationSettings>(key);
      queryClient.setQueryData<ExpertNotificationSettings>(key, { enabled });
      return { previous };
    },
    onError(_error, _enabled, context) {
      queryClient.setQueryData(key, context?.previous);
      onToast({ message: "Couldn't change notifications. Try again.", tone: "error" });
    },
    onSuccess(saved) {
      queryClient.setQueryData(key, saved);
      onToast({
        message: saved.enabled
          ? `You'll hear when ${expertName} finishes or needs you.`
          : `Notifications from ${expertName} are off.`,
        tone: "success",
      });
    },
  });
  const enabled = settings.data?.enabled;

  function toggleNotifications() {
    if (enabled === undefined || toggle.isPending) return;
    toggle.mutate(!enabled);
  }

  return {
    // Unknown until the server answers; a server without the switch never does.
    enabled,
    toggle: toggleNotifications,
  };
}
