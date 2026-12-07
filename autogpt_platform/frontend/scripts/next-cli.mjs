import { spawnSync } from "node:child_process";
import { createRequire } from "node:module";
import { dirname, resolve } from "node:path";

const require = createRequire(import.meta.url);
const [command, ...args] = process.argv.slice(2);

if (command !== "lint" && command !== "build") {
  throw new Error("Expected lint or build");
}

function run(packageName, executable, arguments_) {
  const directory = dirname(require.resolve(`${packageName}/package.json`));
  const result = spawnSync(
    process.execPath,
    [resolve(directory, executable), ...arguments_],
    { stdio: "inherit" },
  );
  if (result.error) throw result.error;
  if (result.status !== 0) process.exit(result.status ?? 1);
}

if (command === "lint" || process.env.NEXT_SKIP_BUILD_CHECKS !== "true") {
  run("eslint", "bin/eslint.js", [
    "app",
    "pages",
    "components",
    "lib",
    "src",
    "--ext",
    ".js,.mjs,.cjs,.jsx,.ts,.mts,.cts,.tsx",
    "--no-error-on-unmatched-pattern",
    "--cache",
    "--cache-location",
    ".next/cache/eslint/",
    ...(command === "lint" ? args : []),
  ]);
}

if (command === "build") {
  run("next", "dist/bin/next", ["build", ...args]);
}
