// @vitest-environment node
import { spawnSync } from "node:child_process";
import {
  chmodSync,
  copyFileSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";

const SCRIPT = join(__dirname, "knip-check.mjs");
const LIVE_FILE = "src/LibraryDialog.tsx";
const FOUND_FILE = "src/new/Card.tsx";

let project = "";

afterEach(() => {
  rmSync(project, { recursive: true, force: true });
});

describe("knip-check", () => {
  it.each([
    // The listed export is the one found.
    { listedFile: FOUND_FILE, passes: true },
    // The listed one was put to use, and its file is still there.
    { listedFile: LIVE_FILE, passes: false },
    // Its file is gone, and a file of the same name elsewhere has one too.
    { listedFile: "src/old/Card.tsx", passes: false },
    // Its file is gone, and the export turned up in a file of another name.
    { listedFile: "src/old/Other.tsx", passes: false },
  ])(
    "lets a default export listed in $listedFile cover only itself",
    ({ listedFile, passes }) => {
      project = makeProject({
        baseline: `${listedFile}: exports default\n`,
        knipIssues: [
          { file: FOUND_FILE, exports: [{ name: "default", line: 3 }] },
        ],
      });

      // No GITHUB_* variables, so CI's job summary never gets the fixture's findings.
      const result = spawnSync(process.execPath, ["scripts/knip-check.mjs"], {
        cwd: project,
        encoding: "utf8",
        env: {
          NODE_ENV: "test",
          PATH: `${join(project, "bin")}:${process.env.PATH}`,
        },
      });

      expect(result.status).toBe(passes ? 0 : 1);
      expect(result.stdout.includes(`${FOUND_FILE}:3: unused exports`)).toBe(
        !passes,
      );
    },
  );
});

function makeProject({
  baseline,
  knipIssues,
}: {
  baseline: string;
  knipIssues: object[];
}) {
  const root = mkdtempSync(join(tmpdir(), "knip-check-"));
  for (const file of ["scripts/knip-check.mjs", LIVE_FILE, "bin/pnpm"]) {
    mkdirSync(join(root, dirname(file)), { recursive: true });
  }
  copyFileSync(SCRIPT, join(root, "scripts/knip-check.mjs"));
  writeFileSync(
    join(root, LIVE_FILE),
    "export default function LibraryDialog() {}\n",
  );
  writeFileSync(join(root, "knip-baseline.txt"), baseline);
  writeFileSync(
    join(root, "knip-output.json"),
    JSON.stringify({ issues: knipIssues }),
  );
  // Stands in for `pnpm exec knip`, which the script runs for its findings.
  writeFileSync(
    join(root, "bin/pnpm"),
    `#!/bin/sh\ncat "${join(root, "knip-output.json")}"\n`,
  );
  chmodSync(join(root, "bin/pnpm"), 0o755);
  return root;
}
