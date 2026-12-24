// Adds the iPhone's Shortcuts and Siri actions (App Intents) to the app.
// The Swift lives in ./swift and goes into the app target itself, not an
// extension, so the actions run in the app and read its own files.
const fs = require("fs");
const path = require("path");
const { IOSConfig, withXcodeProject } = require("expo/config-plugins");

const SOURCE_DIR = path.join(__dirname, "swift");
const FOLDER = "AppIntents";
const SCHEME_TOKEN = "__APP_SCHEME__";

function appScheme(config) {
  const scheme = Array.isArray(config.scheme) ? config.scheme[0] : config.scheme;
  if (!scheme) throw new Error("withAppIntents: the app needs a `scheme` for its prompt link.");
  return scheme;
}

function withAppIntents(config) {
  return withXcodeProject(config, (cfg) => {
    const { platformProjectRoot, projectName } = cfg.modRequest;
    const scheme = appScheme(cfg);
    const targetDir = path.join(platformProjectRoot, projectName, FOLDER);
    fs.mkdirSync(targetDir, { recursive: true });

    const files = fs.readdirSync(SOURCE_DIR).filter((name) => name.endsWith(".swift")).sort();
    for (const name of files) {
      const source = fs.readFileSync(path.join(SOURCE_DIR, name), "utf8");
      fs.writeFileSync(path.join(targetDir, name), source.replaceAll(SCHEME_TOKEN, scheme));
      IOSConfig.XcodeUtils.addBuildSourceFileToGroup({
        filepath: path.join(projectName, FOLDER, name),
        groupName: projectName,
        project: cfg.modResults,
      });
    }
    return cfg;
  });
}

module.exports = withAppIntents;
