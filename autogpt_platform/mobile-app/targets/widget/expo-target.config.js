// The iPhone's widget extension. One target holds every widget and Live
// Activity the app has; AutoGPTWidgets.swift lists them.
/** @type {import('@bacons/apple-targets/app.plugin').ConfigFunction} */
module.exports = (config) => ({
  type: "widget",
  name: "AutoGPTWidgets",
  displayName: "AutoGPT",
  deploymentTarget: "17.0",
  colors: {
    $accent: "#7733F5",
    $widgetBackground: { light: "#F9F9FA", dark: "#16161A" },
    brand: "#7733F5",
    textPrimary: { light: "#141414", dark: "#F4F4F5" },
    textMuted: { light: "#83838C", dark: "#71717A" },
    needsYou: { light: "#D97706", dark: "#FBBF24" },
    working: { light: "#16A34A", dark: "#4ADE80" },
  },
  entitlements: {
    // The snapshot the app writes (src/features/homeWidget/widgetStore.ts)
    // and the expert avatars it saves for the Live Activity
    // (modules/task-activity/ios/AvatarStore.swift).
    "com.apple.security.application-groups":
      config.ios.entitlements["com.apple.security.application-groups"],
  },
});
