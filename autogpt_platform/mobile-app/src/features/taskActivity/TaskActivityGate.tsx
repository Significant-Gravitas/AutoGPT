import { useQueryClient } from "@tanstack/react-query";
import { AppState } from "react-native";

import { useMountEffect } from "@/lib/useMountEffect";

import { liveActivityKeys, useLiveActivitiesOn } from "./liveActivitySwitch";
import { resumeTaskActivities, watchTaskActivities } from "./taskActivity";

/** While signed in: hands the lock screen's activity tokens to the server, when it takes them. */
export function TaskActivityGate() {
  const queryClient = useQueryClient();
  const isOn = useLiveActivitiesOn();

  useMountEffect(() => {
    // Back in the app: ask again whether the server takes them.
    const appState = AppState.addEventListener("change", (state) => {
      if (state === "active") {
        void queryClient.invalidateQueries({ queryKey: liveActivityKeys.config });
      }
    });
    return () => appState.remove();
  });

  if (!isOn) return null;
  return <TaskActivityWatcher />;
}

function TaskActivityWatcher() {
  useMountEffect(() => {
    const stopWatching = watchTaskActivities();
    // Back in the app: a token that failed to send, or a new previews choice.
    const appState = AppState.addEventListener("change", (state) => {
      if (state === "active") resumeTaskActivities();
    });
    return () => {
      stopWatching();
      appState.remove();
    };
  });
  return null;
}
