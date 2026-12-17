import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";

/** One class, tone or import that breaks part 5's colour rules. */
export interface ColourHit {
  file: string;
  line: number;
  rule: string;
  match: string;
}

/** A use the rules allow by name: StepChip's done tick on its pale green. */
export interface AllowedUse {
  file: string;
  match: string;
}

/** The folders that draw Home's tasks and the chat's task cards, from the
 *  `(platform)` folder. */
export const TASK_SOURCE_ROOTS = [
  "home/components/HomeTasks",
  "home/components/HomeTasksFeed",
  "copilot/components/ChatTasks",
  "copilot/components/ExpertTaskCard",
];

export const ALLOWED: AllowedUse[] = [
  {
    file: "CardStepper/StepChip.tsx",
    match: "success-surface",
  },
];

// The one file a solid status hue may fill: the small status dot.
const DOT_FILE = "TaskStatusDot.tsx";

const CLASS_RULES: { rule: string; pattern: RegExp }[] = [
  {
    rule: "brand or accent class",
    pattern:
      /\b(?:bg|text|border|ring|outline|fill|stroke|from|via|to|shadow|divide|decoration|caret|placeholder)-(?:brand|accent)\b/g,
  },
  {
    rule: "tinted surface",
    pattern: /\b(?:info|warning|success|error)-surface\b/g,
  },
  {
    rule: "solid hue fill",
    pattern: /\bbg-(?:warning|info|success|error)(?![\w-])/g,
  },
];

const TONE_RULE = {
  rule: "brand or accent tone",
  pattern: /(["'`])(?:brand|accent)(?:-[a-z]+)*\1/g,
};

const PILL_IMPORTS = new Set(["Badge", "RunStatusBadge"]);
const IMPORT = /\bimport\s+(?:type\s+)?([^;]*?)\s+from\s+["']([^"']+)["']/g;

/** Every hit in one file's source. Comments may name a class they do not
 *  use, so they are blanked first (keeping the line numbers). */
export function scanSource(
  file: string,
  source: string,
  allowed: AllowedUse[] = [],
): ColourHit[] {
  const code = blankComments(source);
  const hits = [
    ...classHits(code, file),
    ...findAll(code, TONE_RULE.pattern).map((found) => ({
      file,
      line: lineOf(code, found.index),
      rule: TONE_RULE.rule,
      match: found.text,
    })),
    ...pillImports(code, file),
  ].sort((a, b) => a.line - b.line);
  return dropAllowed(hits, allowed);
}

/** The class rules alone, for a rendered element's class list. */
export function classHits(classes: string, file = ""): ColourHit[] {
  return CLASS_RULES.flatMap(({ rule, pattern }) =>
    findAll(classes, pattern)
      .filter(
        () => !(rule === "solid hue fill" && path.basename(file) === DOT_FILE),
      )
      .map((found) => ({
        file,
        line: lineOf(classes, found.index),
        rule,
        match: found.text,
      })),
  );
}

export function formatHit(hit: ColourHit) {
  return `${hit.file}:${hit.line} ${hit.rule}: ${hit.match}`;
}

/** The task folders' own source: no tests, stories or fixtures. Paths are
 *  relative to the `(platform)` folder. */
export function readTaskSources(platformDir: string) {
  return TASK_SOURCE_ROOTS.flatMap((root) =>
    listSources(path.join(platformDir, root)),
  ).map((absolute) => ({
    file: path.relative(platformDir, absolute).split(path.sep).join("/"),
    source: readFileSync(absolute, "utf8"),
  }));
}

export function scanTaskSources(platformDir: string) {
  return readTaskSources(platformDir).flatMap(({ file, source }) =>
    scanSource(file, source, ALLOWED),
  );
}

function listSources(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      return /^__(tests|fixtures)__$/.test(entry.name) ? [] : listSources(full);
    }
    const isSource =
      /\.tsx?$/.test(entry.name) && !entry.name.endsWith(".d.ts");
    const isAside =
      /\.(test|spec|stories)\.tsx?$/.test(entry.name) ||
      /[Ss]tory|[Ff]ixtures?/.test(entry.name);
    return isSource && !isAside ? [full] : [];
  });
}

function pillImports(code: string, file: string): ColourHit[] {
  return findAll(code, IMPORT).flatMap((found) => {
    const [, names, from] = found.groups;
    const named = names
      .replace(/[{}]/g, " ")
      .split(/[\s,]+/)
      .filter((name) => PILL_IMPORTS.has(name));
    const fromPill = [...PILL_IMPORTS].find((name) =>
      from.endsWith(`/${name}/${name}`),
    );
    const match = named[0] ?? fromPill;
    if (!match) return [];
    return [
      {
        file,
        line: lineOf(code, found.index),
        rule: "filled status pill",
        match,
      },
    ];
  });
}

function dropAllowed(hits: ColourHit[], allowed: AllowedUse[]) {
  const left = [...allowed];
  return hits.filter((hit) => {
    const index = left.findIndex(
      (use) => hit.file.endsWith(use.file) && hit.match.includes(use.match),
    );
    if (index === -1) return true;
    left.splice(index, 1);
    return false;
  });
}

function findAll(text: string, pattern: RegExp) {
  return [...text.matchAll(new RegExp(pattern.source, pattern.flags))].map(
    (found) => ({
      index: found.index ?? 0,
      text: found[0],
      groups: [...found],
    }),
  );
}

function lineOf(text: string, index: number) {
  return text.slice(0, index).split("\n").length;
}

function blankComments(source: string) {
  const blank = (text: string) => text.replace(/[^\n]/g, " ");
  return source
    .replace(/\/\*[\s\S]*?\*\//g, blank)
    .replace(/^[ \t]*\/\/.*$/gm, blank);
}
