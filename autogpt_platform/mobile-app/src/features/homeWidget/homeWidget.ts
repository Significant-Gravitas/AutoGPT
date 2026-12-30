import { hashKey, type QueryClient } from "@tanstack/react-query";
import { Platform } from "react-native";

import { getHome, homeKeys, type HomeDashboard } from "@/lib/api/home";
import { sessionMark } from "@/lib/auth/token";

import { currentAskToken, rotateAskToken, takeAskToken } from "./askToken";
import { widgetSnapshot } from "./snapshot";
import { saveWidgetSnapshot } from "./widgetStore";

// The home-screen widget shows what Home shows above the composer. The app
// writes it a snapshot each time it loads the Home feed: on Home, when a push
// arrives, and when the app comes back to the front.
const HOME_HASH = hashKey(homeKeys.dashboard);
const HAS_WIDGETS = Platform.OS === "ios" || Platform.OS === "android";

let client: QueryClient | null = null;

function write(dashboard: HomeDashboard, loadedAt?: number) {
  // No session: a fetch that finished after a sign-out.
  if (sessionMark() === null) return;
  try {
    saveWidgetSnapshot(JSON.stringify(widgetSnapshot(dashboard, currentAskToken(), loadedAt)));
  } catch {
    // The widget keeps its last snapshot; the next load tries again.
  }
}

/** Keeps the widget in step with the Home feed. */
export function syncHomeWidget(queryClient: QueryClient) {
  if (!HAS_WIDGETS) return;
  client = queryClient;
  queryClient.getQueryCache().subscribe((event) => {
    if (event.type !== "updated" || event.action.type !== "success") return;
    if (event.query.queryHash !== HOME_HASH) return;
    const dashboard = event.query.state.data as HomeDashboard | undefined;
    if (dashboard) write(dashboard);
  });
}

/** Loads the Home feed again, even with Home closed, so the widget catches up. */
export function refreshHomeWidget() {
  const queryClient = client;
  if (!queryClient || sessionMark() === null) return;
  // A load already under way may have left before the change that brought us
  // here, so start a new one instead of joining it.
  void queryClient
    .cancelQueries({ queryKey: homeKeys.dashboard, exact: true })
    .then(() => {
      if (sessionMark() === null) return;
      return queryClient.prefetchQuery({
        queryKey: homeKeys.dashboard,
        queryFn: getHome,
        staleTime: 0,
      });
    });
}

/**
 * The widget's Ask Otto link. A pass that matches starts the microphone once;
 * the widget then gets a new pass with the next snapshot.
 */
export function takeWidgetDictation(token: string) {
  const until = takeAskToken(token);
  // The new pass goes out with the feed as last loaded, and its load time.
  const cached = client?.getQueryState<HomeDashboard>(homeKeys.dashboard);
  if (until !== undefined && cached?.data) write(cached.data, cached.dataUpdatedAt);
  return until;
}

/** At sign-out: the widget forgets the account and its pass stops working. */
export function clearHomeWidget() {
  if (!HAS_WIDGETS) return;
  rotateAskToken();
  try {
    saveWidgetSnapshot(null);
  } catch {
    // Nothing saved to remove.
  }
}
