import path from "node:path";
import { describe, expect, test } from "vitest";
import {
  ALLOWED,
  TASK_SOURCE_ROOTS,
  formatHit,
  readTaskSources,
  scanSource,
  scanTaskSources,
} from "./colourRoles";

// Part 5 of the second pass: Home and the task cards stay close to
// monochrome. A hue is a small mark (TaskStatusDot, StepChip's done tick),
// never a fill behind text; no brand or accent; no tinted panel; no filled
// status pill. The scan reads the source of every task folder, so a class
// that only shows in one state is caught too.

const PLATFORM = path.resolve(__dirname, "..", "..");

describe("the colour scanner", () => {
  test("a hue fill behind a text span fails", () => {
    const hits = scanSource(
      "Foo/Foo.tsx",
      `export function Foo() {
  return <span className="rounded-pill bg-warning px-2">Needs you</span>;
}`,
    );
    expect(hits.map(formatHit)).toEqual([
      "Foo/Foo.tsx:2 solid hue fill: bg-warning",
    ]);
  });

  test("the same class in TaskStatusDot.tsx passes", () => {
    expect(
      scanSource(
        "ChatTasks/components/TaskStatusDot/TaskStatusDot.tsx",
        `const TONES = { needs_you: "bg-warning", new: "bg-info" };`,
      ),
    ).toEqual([]);
  });

  test("a Badge or RunStatusBadge import fails, on the import's line", () => {
    const hits = scanSource(
      "Foo/Foo.tsx",
      `import { Text } from "@/components/atoms/Text/Text";
import {
  Badge,
} from "@/components/atoms/Badge/Badge";
import { RunStatusBadge } from "@/components/molecules/RunStatusBadge/RunStatusBadge";`,
    );
    expect(hits.map(formatHit)).toEqual([
      "Foo/Foo.tsx:2 filled status pill: Badge",
      "Foo/Foo.tsx:5 filled status pill: RunStatusBadge",
    ]);
  });

  test("a brand or accent class fails, with any prefix or opacity", () => {
    const hits = scanSource(
      "Foo/jump.ts",
      `const ON = ["outline-brand/40", "focus-visible:outline-brand/40"];
const A = "text-accent-strong";
const B = "hover:bg-brand-hover";`,
    );
    expect(hits.map(formatHit)).toEqual([
      "Foo/jump.ts:1 brand or accent class: outline-brand",
      "Foo/jump.ts:1 brand or accent class: outline-brand",
      "Foo/jump.ts:2 brand or accent class: text-accent",
      "Foo/jump.ts:3 brand or accent class: bg-brand",
    ]);
  });

  test("a brand or accent tone fails, as a prop or in an object", () => {
    const hits = scanSource(
      "Foo/Step.tsx",
      `const LOOK = { doing: { iconTone: "brand" } };
<Icon icon={CircleIcon} size={14} tone="brand" />;
<Text tone={live ? "accent" : "secondary"}>x</Text>;`,
    );
    expect(hits.map(formatHit)).toEqual([
      'Foo/Step.tsx:1 brand or accent tone: "brand"',
      'Foo/Step.tsx:2 brand or accent tone: "brand"',
      'Foo/Step.tsx:3 brand or accent tone: "accent"',
    ]);
  });

  test("a tinted surface fails, a hue fill on a bar too", () => {
    const hits = scanSource(
      "Foo/Notice.tsx",
      `<div className="rounded-xl bg-info-surface px-3">
<div className="ring-1 ring-warning-surface" />
<span className={cn("h-1 rounded-full", now ? "bg-info" : "bg-warning")} />`,
    );
    expect(hits.map(formatHit)).toEqual([
      "Foo/Notice.tsx:1 tinted surface: info-surface",
      "Foo/Notice.tsx:2 tinted surface: warning-surface",
      "Foo/Notice.tsx:3 solid hue fill: bg-info",
      "Foo/Notice.tsx:3 solid hue fill: bg-warning",
    ]);
  });

  test("a status word in its hue's text tone is not a fill", () => {
    expect(
      scanSource(
        "Foo/Line.tsx",
        `<Text tone="warning">Needs you</Text>; const a = "text-info"; const b = "border-error";`,
      ),
    ).toEqual([]);
  });

  test("comments may name a class they do not use", () => {
    expect(
      scanSource(
        "Foo/Mark.tsx",
        `// The jump mark used to be outline-brand/40; it is grey now.
/** Never bg-warning-surface: a hue is a small mark. */
const ON = ["outline-border-strong"]; {/* not tone="brand" */}`,
      ),
    ).toEqual([]);
  });

  test("StepChip's done tick is the one allowed line, once", () => {
    const chip = "HomeTasks/components/CardStepper/StepChip.tsx";
    expect(
      scanSource(chip, `isDone && "bg-success-surface",`, ALLOWED),
    ).toEqual([]);
    expect(
      scanSource(
        chip,
        `isDone && "bg-success-surface",\nisNew && "bg-success-surface",`,
        ALLOWED,
      ).map(formatHit),
    ).toEqual([`${chip}:2 tinted surface: success-surface`]);
    expect(
      scanSource("Foo/Other.tsx", `"bg-success-surface"`, ALLOWED).map(
        formatHit,
      ),
    ).toEqual(["Foo/Other.tsx:1 tinted surface: success-surface"]);
  });
});

describe("Home and the task cards", () => {
  test("the scan reads every task folder", () => {
    const files = readTaskSources(PLATFORM).map((source) => source.file);
    for (const root of TASK_SOURCE_ROOTS) {
      expect(files.some((file) => file.startsWith(`${root}/`))).toBe(true);
    }
    expect(files).toContain(
      "copilot/components/ChatTasks/components/TaskStatusDot/TaskStatusDot.tsx",
    );
    expect(files).toContain(
      "home/components/HomeTasks/components/CardStepper/StepChip.tsx",
    );
    expect(files.some((file) => /__tests__|__fixtures__/.test(file))).toBe(
      false,
    );
    expect(
      files.some((file) => /stories|[Ss]tory|[Ff]ixtures/.test(file)),
    ).toBe(false);
  });

  test("use no brand, accent, tinted surface, hue fill or status pill", () => {
    expect(scanTaskSources(PLATFORM).map(formatHit)).toEqual([]);
  });
});
