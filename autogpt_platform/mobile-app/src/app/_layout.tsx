import "@/polyfills";
import "@/features/push/pushSetup";

import { QueryClientProvider } from "@tanstack/react-query";
import {
  DarkTheme,
  DefaultTheme,
  Stack,
  ThemeProvider,
  type Theme,
} from "expo-router";
import { ShareIntentProvider } from "expo-share-intent";
import { StatusBar } from "expo-status-bar";
import { GestureHandlerRootView } from "react-native-gesture-handler";
import { KeyboardProvider } from "react-native-keyboard-controller";

import { startAnalytics, trackScreen } from "@/lib/analytics/client";
import { focusedRouteNames, screenName } from "@/lib/analytics/rules";
import { applyAppearance, readAppearance } from "@/lib/appearance";
import { useSession } from "@/lib/auth/nativeSession";
import { CachePersistence } from "@/components/CachePersistence";
import { syncHomeWidget } from "@/features/homeWidget/homeWidget";
import { usePlanGate } from "@/features/plan/usePlanGate";
import { ShareIntake } from "@/features/shareIn/ShareIntake";
import { shareIntentOptions } from "@/features/shareIn/shareIntent";
import { syncShortcutExperts } from "@/features/shortcuts/shortcutExperts";
import { useUpdateGate } from "@/features/update/useUpdateGate";
import { queryClient, signOutIfSessionEnded } from "@/lib/session";
import { createStyles, useColors, useScheme, type Colors, type Scheme } from "@/lib/theme";
import { startMonitoring } from "@/lib/monitoring";
import { useMountEffect } from "@/lib/useMountEffect";

// Before anything renders, so a crash in the first render is reported too.
startMonitoring();
startAnalytics();
syncShortcutExperts(queryClient);
syncHomeWidget(queryClient);

// Before the first render, so the app opens in the scheme picked last time.
applyAppearance(readAppearance());

function navigationTheme(scheme: Scheme, colors: Colors): Theme {
  const base = scheme === "light" ? DefaultTheme : DarkTheme;
  return {
    ...base,
    colors: {
      ...base.colors,
      primary: colors.brand,
      background: colors.background,
      card: colors.surface,
      text: colors.text,
      border: colors.border,
      notification: colors.error,
    },
  };
}

export default function RootLayout() {
  const styles = useStyles();
  const scheme = useScheme();
  const colors = useColors();
  useMountEffect(() => {
    void signOutIfSessionEnded();
  });
  return (
    <GestureHandlerRootView style={styles.root}>
      <KeyboardProvider>
        <QueryClientProvider client={queryClient}>
          <ThemeProvider value={navigationTheme(scheme, colors)}>
            <StatusBar style="auto" />
            {/* Here, so a share that opens the app before sign-in waits for it. */}
            <ShareIntentProvider options={shareIntentOptions()}>
              <RootStack />
            </ShareIntentProvider>
          </ThemeProvider>
        </QueryClientProvider>
      </KeyboardProvider>
    </GestureHandlerRootView>
  );
}

function RootStack() {
  // Read from the phone, so the first render already knows who is signed in.
  const session = useSession();
  const userID = session?.user.id;
  const gate = usePlanGate(userID);
  // An app too old for the server stops before sign-in and the plan check.
  const update = useUpdateGate();
  const isCurrent = update === "ok";
  const canEnterApp = isCurrent && !!session && gate === "open";
  return (
    <>
      {/* Keyed by user: a new account starts from its own saved copy, or none. */}
      {userID ? <CachePersistence key={userID} userID={userID} /> : null}
      <Stack
        screenOptions={{ headerShown: false }}
        screenListeners={{
          state: (event) => trackScreen(screenName(focusedRouteNames(event.data.state))),
        }}
      >
        <Stack.Protected guard={update === "required"}>
          <Stack.Screen name="update-required" />
        </Stack.Protected>
        <Stack.Protected guard={canEnterApp}>
          <Stack.Screen name="(app)" />
          {/* A sign-in in the system browser comes back here. */}
          <Stack.Screen name="integrations/oauth" />
        </Stack.Protected>
        <Stack.Protected guard={isCurrent && !!session && gate === "blocked"}>
          <Stack.Screen name="no-plan" />
        </Stack.Protected>
        <Stack.Protected guard={update === "checking" || (isCurrent && !!session && gate === "loading")}>
          <Stack.Screen name="launch" />
        </Stack.Protected>
        <Stack.Protected guard={isCurrent && !session}>
          <Stack.Screen name="login" />
        </Stack.Protected>
      </Stack>
      <ShareIntake canOpen={canEnterApp} />
    </>
  );
}

const useStyles = createStyles((colors) => ({
  root: { flex: 1, backgroundColor: colors.background },
}));
