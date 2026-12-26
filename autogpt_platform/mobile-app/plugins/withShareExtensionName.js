// expo-share-intent names the share extension's Xcode target from the label
// it gives the extension, and a target called "AutoGPT" would clash with the
// app's own. So the target keeps the plugin's default name, and this puts the
// app's name back on the label the share sheet shows. A plugin that stops
// writing the label it expects fails the build here rather than shipping the
// default one.
const { readFileSync, writeFileSync } = require("node:fs");
const { join } = require("node:path");
const { withFinalizedMod } = require("expo/config-plugins");

module.exports = function withShareExtensionName(config) {
  return withFinalizedMod(config, [
    "ios",
    (modConfig) => {
      const name = modConfig.name;
      const file = join(
        modConfig.modRequest.platformProjectRoot,
        "ShareExtension",
        "ShareExtension-Info.plist",
      );
      const plist = readFileSync(file, "utf8");
      const label = `<string>${name} - Share Extension</string>`;
      if (!plist.includes(label)) {
        throw new Error(`The share extension's label isn't in ${file}.`);
      }
      writeFileSync(file, plist.replace(label, `<string>${name}</string>`));
      return modConfig;
    },
  ]);
};
