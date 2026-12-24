import { existsSync, readdirSync, readFileSync, realpathSync } from "node:fs";
import { join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import {
  buildCatalog,
  CATALOG_FILE,
  FRONTEND_ROOT,
  noteProblems,
  readNotes,
} from "./component-catalog";
import { isSource, SKIP_DIRS, TIERS } from "./component-facts";

const ROOT = realpathSync(FRONTEND_ROOT);
const COMPONENTS = join(ROOT, "src/components");
const catalog = readFileSync(join(ROOT, CATALOG_FILE), "utf8");
const notes = readNotes(ROOT);

// Every folder and loose component file under a tier, read without the
// generator, so a scanning bug there cannot hide a component.
const onDisk = TIERS.flatMap((tier) =>
  readdirSync(join(COMPONENTS, tier), { withFileTypes: true }).flatMap(
    (entry) => {
      if (entry.isDirectory())
        return SKIP_DIRS.has(entry.name) ? [] : [`${tier}/${entry.name}`];
      return isSource(entry.name)
        ? [`${tier}/${entry.name.replace(/\.tsx?$/, "")}`]
        : [];
    },
  ),
);

// Each `- **Name**` line under `## tier`, with its import paths: a `./File`
// path is in the entry's folder.
function catalogEntries() {
  let tier = "";
  return catalog.split("\n").flatMap((line) => {
    tier = line.match(/^## (\w+)$/)?.[1] ?? tier;
    const name = line.match(/^- \*\*([^*]+)\*\*/)?.[1];
    if (!name) return [];
    const key = `${tier}/${name}`;
    const paths = [...line.matchAll(/`(@\/components\/|\.\/)([^`]+)`/g)].map(
      ([, start, rest]) => (start === "./" ? `${key}/${rest}` : rest),
    );
    return [{ key, paths }];
  });
}

const catalogKeys = () => catalogEntries().map(({ key }) => key);

describe("COMPONENTS.md", () => {
  let generated = "";
  beforeAll(async () => {
    generated = await buildCatalog(ROOT);
  }, 60_000);

  it("is what the generator writes (run component-catalog.ts --write)", () => {
    expect(catalog).toBe(generated);
  });

  it("has an entry for every component on disk", () => {
    expect(onDisk.length).toBeGreaterThan(0);
    expect(catalogKeys().sort()).toEqual([...onDisk].sort());
  });

  it("imports from files that exist", () => {
    const entries = catalogEntries();
    expect(entries.filter(({ paths }) => paths.length === 0)).toEqual([]);
    const missing = entries
      .flatMap(({ paths }) => paths)
      .filter(
        (path) =>
          ![".tsx", ".ts"].some((ext) =>
            existsSync(join(COMPONENTS, `${path}${ext}`)),
          ),
      );
    expect(missing).toEqual([]);
  });
});

describe("component-notes.json", () => {
  it("has a non-empty note for every component and none for a missing one", () => {
    expect(noteProblems(onDisk, notes)).toEqual([]);
  });

  it("is sorted by key", () => {
    const keys = Object.keys(notes);
    expect(keys).toEqual([...keys].sort());
  });

  it("reports a missing and a stale note", () => {
    expect(
      noteProblems(["atoms/Button", "atoms/Text"], {
        "atoms/Button": "Use for actions.",
        "atoms/Gone": "Use for nothing.",
      }),
    ).toEqual([
      "atoms/Text: no note in scripts/ds/component-notes.json",
      "atoms/Gone: has a note but no component",
    ]);
  });
});
