import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { AccessibilityInfo, AppState, Linking, Platform } from "react-native";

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
const TURN_ON_FAILED = "Couldn't turn on notifications. Try again.";

export function usePushGroup() {
  const queryClient = useQueryClient();
  const status = useQuery({ queryKey: PUSH_STATUS_KEY, queryFn: pushStatus });
  const [isChanging, setIsChanging] = useState(false);
  const [isShowingPreviews, setIsShowingPreviews] = useState(showPreviews);
  const [isTurnOnFailed, setIsTurnOnFailed] = useState(false);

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
      const next = await request();
      queryClient.setQueryData(PUSH_STATUS_KEY, next);
      return next;
    } finally {
      setIsChanging(false);
    }
  }

  async function setPushOn(isOn: boolean) {
    if (isChanging) return;
    setIsTurnOnFailed(false);
    const next = await change(async () => {
      if (isOn) return registerForPush({ prompt: true });
      await turnPushOff();
      return "off";
    });
    // Allowed, yet the phone couldn't be registered: say why the switch went back.
    if (isOn && next === "off") {
      setIsTurnOnFailed(true);
      // The line is a live region, which only Android reads out.
      if (Platform.OS === "ios") AccessibilityInfo.announceForAccessibility(TURN_ON_FAILED);
    }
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
    turnOnError: isTurnOnFailed ? TURN_ON_FAILED : null,
    setPushOn,
    setPreviews,
    openSettings,
  };
}
