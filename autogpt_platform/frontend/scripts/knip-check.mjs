// Fails on knip findings that knip-baseline.txt does not list.
// `pnpm knip:check` checks; `pnpm knip:baseline` rewrites the list from what knip finds now.
import { spawnSync } from "node:child_process";
import {
  appendFileSync,
  existsSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { basename } from "node:path";

const BASELINE = new URL("../knip-baseline.txt", import.meta.url);
const HEADER = [
  "# Findings that predate the check; `pnpm knip:check` fails only on what this list lacks.",
  "# Delete entries by deleting the code; `pnpm knip:baseline` rewrites the list.",
];

main();

function main() {
  const findings = runKnip();
  if (process.argv.includes("--update")) {
    writeBaseline(findings);
    console.log(`Wrote ${findings.length} entries to knip-baseline.txt`);
    return;
  }
  const { added, stale } = compare(findings, readBaseline());
  report({ added, stale });
  process.exitCode = added.length ? 1 : 0;
}

function runKnip() {
  const result = spawnSync(
    "pnpm",
    ["exec", "knip", "--no-progress", "--reporter", "json", "--no-exit-code"],
    { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 },
  );
  if (result.status !== 0) {
    process.stderr.write(result.stdout + result.stderr);
    process.exit(2);
  }
  return JSON.parse(result.stdout).issues.flatMap(findingsOfFile);
}

function compare(findings, baseline) {
  const unlisted = countBy(findings.map((f) => f.key));
  const stale = countBy(baseline);
  for (const key of baseline) decrement(unlisted, key);
  for (const finding of findings) decrement(stale, finding.key);
  const added = findings.filter((f) => {
    if (!unlisted.get(f.key)) return false;
    decrement(unlisted, f.key);
    return true;
  });
  return {
    added,
    stale: [...stale].flatMap(([key, n]) => Array(n).fill(key)),
  };
}

function report({ added, stale }) {
  const inCI = process.env.GITHUB_ACTIONS === "true";
  for (const f of added) {
    const message = `unused ${f.type}: '${f.name}'`;
    console.log(`${f.file}:${f.line}: ${message}`);
    if (inCI) {
      console.log(
        `::error file=autogpt_platform/frontend/${f.file},line=${f.line},title=Unused code::${message}`,
      );
    }
  }
  if (added.length) {
    console.log(
      [
        "",
        `${added.length} finding(s) knip-baseline.txt does not list. Delete the code, or use it.`,
        "- Used where knip cannot see it (a config file a script names, a file loaded by URL):",
        "  add it to `entry` or `ignore` in knip.json; for an export, tag it `/** @public */`.",
        "- You moved or renamed a listed one, or its user lands in a later PR of your stack:",
        "  run `pnpm knip:baseline` and commit knip-baseline.txt.",
      ].join("\n"),
    );
  }
  if (stale.length) {
    console.log(
      `\n${stale.length} knip-baseline.txt entries are gone; \`pnpm knip:baseline\` drops them.`,
    );
  }
  if (!added.length) console.log("No new unused code.");
  if (inCI && added.length && process.env.GITHUB_STEP_SUMMARY) {
    const lines = added.map(
      (f) => `- \`${f.file}:${f.line}\` ${f.type} \`${f.name}\``,
    );
    appendFileSync(
      process.env.GITHUB_STEP_SUMMARY,
      `### Unused code knip-baseline.txt does not list\n\n${lines.join("\n")}\n`,
    );
  }
}

function findingsOfFile(issue) {
  return Object.entries(issue)
    .filter(([type]) => type !== "file")
    .flatMap(([type, entries]) =>
      itemsOf(entries).map(({ name, line }) => {
        const label = type === "files" ? basename(issue.file) : name;
        return {
          file: issue.file,
          type,
          name: label,
          line: line ?? 1,
          key: `${issue.file}: ${type} ${label}`,
        };
      }),
    );
}

function itemsOf(entries) {
  if (!Array.isArray(entries)) {
    return Object.entries(entries ?? {}).flatMap(([namespace, members]) =>
      Object.keys(members).map((name) => ({ name: `${namespace}.${name}` })),
    );
  }
  return entries.map((entry) =>
    Array.isArray(entry)
      ? {
          name: entry
            .map((e) => e.name)
            .sort()
            .join("|"),
          line: entry[0]?.line,
        }
      : {
          name: entry.namespace
            ? `${entry.namespace}.${entry.name}`
            : entry.name,
          line: entry.line,
        },
  );
}

function readBaseline() {
  if (!existsSync(BASELINE)) return [];
  return readFileSync(BASELINE, "utf8")
    .split("\n")
    .filter((line) => line && !line.startsWith("#"));
}

function writeBaseline(findings) {
  const keys = findings.map((f) => f.key).sort();
  writeFileSync(BASELINE, [...HEADER, ...keys, ""].join("\n"));
}

function countBy(keys) {
  const counts = new Map();
  for (const key of keys) counts.set(key, (counts.get(key) ?? 0) + 1);
  return counts;
}

function decrement(counts, key) {
  const n = counts.get(key) ?? 0;
  if (n > 1) counts.set(key, n - 1);
  else counts.delete(key);
}
