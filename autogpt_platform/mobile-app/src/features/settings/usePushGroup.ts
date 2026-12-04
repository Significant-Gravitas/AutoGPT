import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { AccessibilityInfo, AppState, Linking, Platform } from "react-native";

import { showPreviews } from "@/features/push/pushState";
import {
  pushStatus,
  registerForPush,
  turnPushOff,
  updatePreviews,
  type PushStatus,
} from "@/features/push/registerForPush";
import { useMountEffect } from "@/lib/useMountEffect";

// Read from the phone, never saved with the rest of the cache.
const PUSH_STATUS_KEY = ["push", "status"] as const;
const TURN_ON_FAILED = "Couldn't turn on notifications. Try again.";
const PREVIEWS_FAILED = "Couldn't change previews. Try again.";

export function usePushGroup() {
  const queryClient = useQueryClient();
  const status = useQuery({ queryKey: PUSH_STATUS_KEY, queryFn: pushStatus });
  const [isChanging, setIsChanging] = useState(false);
  const [isShowingPreviews, setIsShowingPreviews] = useState(showPreviews);
  const [error, setError] = useState<string | null>(null);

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

  function showError(message: string) {
    setError(message);
    // The line is a live region, which only Android reads out.
    if (Platform.OS === "ios") AccessibilityInfo.announceForAccessibility(message);
  }

  async function setPushOn(isOn: boolean) {
    if (isChanging) return;
    setError(null);
    const next = await change(async () => {
      if (isOn) return registerForPush({ prompt: true });
      await turnPushOff();
      return "off";
    });
    if (isOn && next === "off") showError(TURN_ON_FAILED);
  }

  async function setPreviews(isOn: boolean) {
    if (isChanging) return;
    setError(null);
    setIsShowingPreviews(isOn);
    setIsChanging(true);
    try {
      if (!(await updatePreviews(isOn))) {
        setIsShowingPreviews(!isOn);
        showError(PREVIEWS_FAILED);
      }
    } finally {
      setIsChanging(false);
    }
  }

  function openSettings() {
    Linking.openSettings().catch(() => undefined);
  }

  return {
    status: status.data ?? null,
    isChanging,
    isShowingPreviews,
    error,
    setPushOn,
    setPreviews,
    openSettings,
  };
}
