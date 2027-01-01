import "expo-router/entry";

import { Platform } from "react-native";
import { registerWidgetTaskHandler } from "react-native-android-widget";

import { widgetTaskHandler } from "@/features/homeWidget/android/widgetTaskHandler";

// Android draws the home-screen widgets in a background task, which can run
// with the app closed, so the handler is registered before any screen.
if (Platform.OS === "android") registerWidgetTaskHandler(widgetTaskHandler);
