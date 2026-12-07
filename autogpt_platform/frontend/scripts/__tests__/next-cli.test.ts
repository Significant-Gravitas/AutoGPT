// @vitest-environment node
import { spawnSync } from "node:child_process";
import {
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test } from "vitest";

function invoke(args: string[], environment: Record<string, string> = {}) {
  const prefix = join(tmpdir(), "autogpt-next-cli-");
  const directory = mkdtempSync(prefix);
  const trace = join(directory, "calls.jsonl");
  try {
    writeFileSync(trace, "");
    for (const [name, executable] of [
      ["eslint", "bin/eslint.js"],
      ["next", "dist/bin/next"],
    ]) {
      const packageDirectory = join(directory, "node_modules", name);
      const script = join(packageDirectory, executable);
      mkdirSync(dirname(script), { recursive: true });
      writeFileSync(join(packageDirectory, "package.json"), "{}");
      writeFileSync(
        script,
        `require('node:fs').appendFileSync(process.env.CLI_TRACE, JSON.stringify({name: '${name}', args: process.argv.slice(2)}) + '\\n');
process.exit(Number(process.env.${name === "eslint" ? "LINT_EXIT" : "BUILD_EXIT"} || 0));`,
      );
    }
    const entry = join(directory, "next-cli.mjs");
    copyFileSync(
      fileURLToPath(new URL("../next-cli.mjs", import.meta.url)),
      entry,
    );
    const result = spawnSync(process.execPath, [entry, ...args], {
      cwd: directory,
      encoding: "utf8",
      env: {
        ...process.env,
        NEXT_SKIP_BUILD_CHECKS: "false",
        CLI_TRACE: trace,
        ...environment,
      },
    });
    if (result.error) throw result.error;
    const calls = readFileSync(trace, "utf8")
      .split("\n")
      .filter(Boolean)
      .map((line) => JSON.parse(line) as { name: string; args: string[] });
    return { status: result.status, calls };
  } finally {
    if (!directory.startsWith(prefix))
      throw new Error("Unexpected test directory");
    rmSync(directory, { recursive: true, force: true });
  }
}

test("a build lints first and preserves the requested compiler arguments", () => {
  const { status, calls } = invoke(["build", "--turbopack"]);
  expect(status).toBe(0);
  expect(calls.map((call) => call.name)).toEqual(["eslint", "next"]);
  expect(calls[1].args).toEqual(["build", "--turbopack"]);
});

test("lint errors prevent a build from starting", () => {
  const { status, calls } = invoke(["build"], { LINT_EXIT: "1" });
  expect(status).toBe(1);
  expect(calls.map((call) => call.name)).toEqual(["eslint"]);
});

test("CI can run build checks separately without hiding a failed build", () => {
  const { status, calls } = invoke(["build", "--turbopack"], {
    NEXT_SKIP_BUILD_CHECKS: "true",
    BUILD_EXIT: "2",
  });
  expect(status).toBe(2);
  expect(calls.map((call) => call.name)).toEqual(["next"]);
});

test("explicit lint still runs with CI build-check skipping enabled", () => {
  const { status, calls } = invoke(["lint", "--fix"], {
    NEXT_SKIP_BUILD_CHECKS: "true",
    LINT_EXIT: "1",
  });
  expect(status).toBe(1);
  expect(calls.map((call) => call.name)).toEqual(["eslint"]);
  expect(calls[0].args.at(-1)).toBe("--fix");
});
