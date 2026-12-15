import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

// Safari before 16.4 cannot parse regex lookbehind, and a lookbehind regex
// literal makes the whole chunk fail to load there (BUILDER-7Q5).
const LOOKBEHIND = /\(\?<[!=]/;

function sourceFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      return entry.name === "__generated__" ? [] : sourceFiles(full);
    }
    if (!/\.(ts|tsx)$/.test(entry.name) || /\.test\.tsx?$/.test(entry.name)) {
      return [];
    }
    return [full];
  });
}

describe("regex lookbehind", () => {
  it("is not used in shipped source", () => {
    const root = path.resolve(__dirname);
    const offenders = sourceFiles(root)
      .filter((file) => LOOKBEHIND.test(readFileSync(file, "utf8")))
      .map((file) => path.relative(root, file));
    expect(offenders).toEqual([]);
  });
});
