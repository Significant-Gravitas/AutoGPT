import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { AppState, Linking } from "react-native";

import { saveShowPreviews, showPreviews } from "@/features/push/pushState";
import {
  pushStatus,
  registerForPush,
  turnPushOff,
  type PushStatus,
} from "@/features/push/registerForPush";
import { useMountEffect } from "@/lib/useMountEffect";

// Read from the phone, never saved with the rest of the cache.
const PUSH_STATUS_KEY = ["push", "status"] as const;

export function usePushGroup() {
  const queryClient = useQueryClient();
  const status = useQuery({ queryKey: PUSH_STATUS_KEY, queryFn: pushStatus });
  const [isChanging, setIsChanging] = useState(false);
  const [isShowingPreviews, setIsShowingPreviews] = useState(showPreviews);

  useMountEffect(() => {
    // Back from the phone's settings, where the permission may have changed.
    const subscription = AppState.addEventListener("change", (state) => {
      if (state === "active") {
        void queryClient.invalidateQueries({ queryKey: PUSH_STATUS_KEY });
      }
    });
    return () => subscription.remove();
  });

  async function change(request: () => Promise<PushStatus>) {
    setIsChanging(true);
    try {
      queryClient.setQueryData(PUSH_STATUS_KEY, await request());
    } finally {
      setIsChanging(false);
    }
  }

  function setPushOn(isOn: boolean) {
    if (isChanging) return;
    void change(async () => {
      if (isOn) return registerForPush({ prompt: true });
      await turnPushOff();
      return "off";
    });
  }

  function setPreviews(isOn: boolean) {
    if (isChanging) return;
    saveShowPreviews(isOn);
    setIsShowingPreviews(isOn);
    void change(() => registerForPush({ prompt: false }));
  }

  function openSettings() {
    Linking.openSettings().catch(() => undefined);
  }

  return {
    status: status.data ?? null,
    isChanging,
    isShowingPreviews,
    setPushOn,
    setPreviews,
    openSettings,
  };
}
