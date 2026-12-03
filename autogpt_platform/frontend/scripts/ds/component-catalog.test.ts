import { existsSync, readdirSync, readFileSync, realpathSync } from "node:fs";
import { dirname, join } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import {
  buildCatalog,
  CATALOG_FILE,
  FRONTEND_ROOT,
  noteProblems,
  readNotes,
} from "./component-catalog";
import { readFacts, type CatalogFacts } from "./component-facts";
import { guideProblems, strayGuides } from "./component-guides";

const ROOT = realpathSync(FRONTEND_ROOT);
const COMPONENTS = join(ROOT, "src/components");
const catalog = readFileSync(join(ROOT, CATALOG_FILE), "utf8");
const notes = readNotes(ROOT);

// The tiers, private sub-folders and source files written out here rather
// than imported from the generator, so a bug there cannot hide a component.
const TIERS = ["atoms", "molecules", "organisms", "layout"];
const SKIP_DIRS = [
  "components",
  "__tests__",
  "__legacy__",
  "assets",
  "styles",
  "tokens",
];
const SOURCE = /\.tsx?$/;
const NOT_SOURCE = /\.(stories|test|fixture)\.tsx?$|\.d\.ts$/;

// Every folder and loose component file under a tier.
const onDisk = TIERS.flatMap((tier) =>
  readdirSync(join(COMPONENTS, tier), { withFileTypes: true }).flatMap(
    (entry) => {
      if (entry.isDirectory())
        return SKIP_DIRS.includes(entry.name) ? [] : [`${tier}/${entry.name}`];
      return SOURCE.test(entry.name) && !NOT_SOURCE.test(entry.name)
        ? [`${tier}/${entry.name.replace(/\.tsx?$/, "")}`]
        : [];
    },
  ),
);

// Every Markdown file anywhere under a tier, as `tier/...`.
const guidePaths = TIERS.flatMap((tier) =>
  readdirSync(join(COMPONENTS, tier), { recursive: true })
    .map(String)
    .filter((path) => path.endsWith(".md"))
    .map((path) => `${tier}/${path}`),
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
    return [{ key, paths, hasGuide: line.includes(" · guide — ") }];
  });
}

const catalogKeys = () => catalogEntries().map(({ key }) => key);

let facts: CatalogFacts;
let generated = "";
beforeAll(async () => {
  facts = readFacts(ROOT);
  generated = await buildCatalog(ROOT, facts);
}, 180_000);

describe("COMPONENTS.md", () => {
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

  it("marks every component that has a guide beside it", () => {
    const marked = catalogEntries()
      .filter(({ hasGuide }) => hasGuide)
      .map(({ key }) => key);
    expect(marked.sort()).toEqual(guidePaths.map(dirname).sort());
  });
});

describe("component guides", () => {
  it("each sit beside a component of their name", () => {
    expect(guidePaths.length).toBeGreaterThan(0);
    expect(strayGuides(guidePaths, onDisk)).toEqual([]);
  });

  it("name only options their components have", () => {
    const guides = Object.fromEntries(
      guidePaths.map((path) => [
        dirname(path),
        readFileSync(join(COMPONENTS, path), "utf8"),
      ]),
    );
    expect(guideProblems(facts, guides)).toEqual([]);
  });
});

describe("guideProblems", () => {
  const badge = {
    name: "Badge",
    parts: [],
    axes: [],
    guideAxes: [
      ["variant", ["info", "solid"]],
      ["size", ["small", "tiny"]],
    ] as [string, string[]][],
  };
  const sample: CatalogFacts = {
    tones: [],
    units: [
      {
        key: "atoms/Badge",
        tier: "atoms",
        name: "Badge",
        path: "atoms/Badge",
        hasStory: false,
        hasGuide: true,
        files: [
          {
            importPath: "@/components/atoms/Badge/Badge",
            file: "Badge.tsx",
            components: [badge],
            values: [],
          },
        ],
      },
    ],
  };
  const check = (markdown: string) =>
    guideProblems(sample, { "atoms/Badge": markdown });

  it("passes options the component has, in prose and examples", () => {
    expect(
      check(
        'Use `variant="info"` with `size="small"`.\n\n```tsx\n<Badge variant="solid" size="tiny">New</Badge>\n```\n',
      ),
    ).toEqual([]);
  });

  it("reports an invented option in prose or a correct example", () => {
    expect(
      check(
        'Use `size="huge"`.\n\n```tsx\n<Badge variant="ghost">New</Badge>\n```\n',
      ),
    ).toEqual([
      'atoms/Badge/Badge.md: Badge has no variant="ghost"',
      'atoms/Badge/Badge.md: Badge has no size="huge"',
    ]);
  });

  it("reads single quotes and spaces around the equals sign", () => {
    expect(
      check(
        "```tsx\n<Badge variant='ghost' size = \"huge\" />\n<Badge variant = 'info' size='tiny' />\n```\n",
      ),
    ).toEqual([
      'atoms/Badge/Badge.md: Badge has no variant="ghost"',
      'atoms/Badge/Badge.md: Badge has no size="huge"',
    ]);
  });

  it("ignores an attribute whose name only ends in an axis name", () => {
    expect(
      check(
        "```tsx\n<Badge data-size='preview' aria-variant=\"x\" variant='info' />\n```\n",
      ),
    ).toEqual([]);
  });

  it("checks another component's options against that component", () => {
    expect(
      check('```tsx\n<Button variant="primary">Go</Button>\n```\n'),
    ).toEqual(['atoms/Badge/Badge.md: Button has no variant="primary"']);
  });

  it("reads text outside a tag, after it too, as the guide's own", () => {
    expect(
      check(
        '```\nIs it a count? → variant="info"\n<Icon /> then size="small"\n```\n',
      ),
    ).toEqual([]);
  });

  it("skips a fenced block marked wrong", () => {
    expect(
      check('```tsx wrong\n<Badge variant="ghost">New</Badge>\n```\n'),
    ).toEqual([]);
  });

  it("reports a guide for a component that does not exist", () => {
    expect(guideProblems(sample, { "atoms/Gone": "" })).toEqual([
      "atoms/Gone/Gone.md: no such component",
    ]);
  });
});

describe("strayGuides", () => {
  it("reports a guide not named after its component folder", () => {
    expect(
      strayGuides(
        [
          "atoms/Button/Button.md",
          "atoms/Button/Notes.md",
          "atoms/Gone/Gone.md",
          "atoms/Button/components/Part/Part.md",
        ],
        ["atoms/Button"],
      ),
    ).toEqual([
      "atoms/Button/Notes.md: not beside a component of that name",
      "atoms/Gone/Gone.md: not beside a component of that name",
      "atoms/Button/components/Part/Part.md: not beside a component of that name",
    ]);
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

  it("reports a note that runs over more than one line", () => {
    expect(
      noteProblems(["atoms/Button"], {
        "atoms/Button": "Use for actions.\n## Injected heading",
      }),
    ).toEqual(["atoms/Button: note has a line break"]);
  });
});
