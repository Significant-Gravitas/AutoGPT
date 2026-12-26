import type { WidgetTaskHandlerProps } from "react-native-android-widget";

import { loadAndroidSnapshot } from "../widgetStore";
import { ANDROID_WIDGETS, androidWidget, type AndroidWidgetName } from "./HomeWidgets";

function isOurs(name: string): name is AndroidWidgetName {
  return (ANDROID_WIDGETS as readonly string[]).includes(name);
}

/**
 * Android asks for a drawing when a widget is added, resized or due for its
 * timed update. It draws the last snapshot the app saved; taps open links
 * themselves, so there is nothing to handle here.
 */
export async function widgetTaskHandler({
  widgetInfo,
  widgetAction,
  renderWidget,
}: WidgetTaskHandlerProps) {
  if (widgetAction === "WIDGET_DELETED" || widgetAction === "WIDGET_CLICK") return;
  if (!isOurs(widgetInfo.widgetName)) return;
  renderWidget(
    androidWidget(widgetInfo.widgetName, await loadAndroidSnapshot(), widgetInfo.height),
  );
}
