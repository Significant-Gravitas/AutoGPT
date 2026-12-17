import { AppState } from "react-native";

import { useMountEffect } from "@/lib/useMountEffect";

import { resumeTaskActivities, watchTaskActivities } from "./taskActivity";

/** While signed in: hands the lock screen's activity tokens to the server. */
export function TaskActivityGate() {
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
