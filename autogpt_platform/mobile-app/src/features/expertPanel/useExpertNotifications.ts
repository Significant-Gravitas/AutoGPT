import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  expertNotificationKeys,
  getExpertNotifications,
  setExpertNotifications,
  type ExpertNotificationSettings,
} from "@/lib/api/expertNotifications";

/** The panel's switch for whether this expert's replies and requests notify you. */
export function useExpertNotifications(expertID: string, isOpen: boolean) {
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
    },
    onSuccess(saved) {
      queryClient.setQueryData(key, saved);
    },
  });

  return {
    // Unknown until the server answers; a server without the switch never does.
    enabled: settings.data?.enabled,
    setEnabled: toggle.mutate,
    isSaving: toggle.isPending,
    hasFailed: toggle.isError,
  };
}
