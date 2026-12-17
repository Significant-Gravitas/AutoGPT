// The iPhone's widget extension. One target holds every widget and Live
// Activity the app has; AutoGPTWidgets.swift lists them.
/** @type {import('@bacons/apple-targets/app.plugin').ConfigFunction} */
module.exports = (config) => ({
  type: "widget",
  name: "AutoGPTWidgets",
  displayName: "AutoGPT",
  deploymentTarget: "16.4",
  entitlements: {
    // The expert avatars the app saves for the Live Activity; see
    // modules/task-activity/ios/AvatarStore.swift.
    "com.apple.security.application-groups":
      config.ios.entitlements["com.apple.security.application-groups"],
  },
});
