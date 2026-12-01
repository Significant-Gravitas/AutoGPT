// @vitest-environment node
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import postcss, { type AcceptedPlugin, type Root } from "postcss";
import { describe, expect, test } from "vitest";
import { modalSizeRem, modalSizes } from "../components/styles";
import { DialogSize } from "../useDialogCtx";

const FRONTEND_ROOT = path.resolve(__dirname, "../../../../..");

// The inline `styling={{ maxWidth }}` values each size replaced at call sites
const REPLACED: [string, DialogSize][] = [
  ["28rem", "sm"],
  ["30rem", "md"],
  ["480px", "md"],
  ["32rem", "lg"],
  ["600px", "xl"],
  ["40rem", "2xl"],
];

interface PostcssConfig {
  plugins: Record<string, Record<string, unknown>>;
}

async function compile(classes: string[]) {
  const require = createRequire(path.join(FRONTEND_ROOT, "package.json"));
  const { default: config }: { default: PostcssConfig } = require(
    path.join(FRONTEND_ROOT, "postcss.config.mjs"),
  );
  const plugins = Object.entries(config.plugins).map(
    ([name, options]) => require(name)(options) as AcceptedPlugin,
  );
  const from = path.join(FRONTEND_ROOT, "src/app/globals.css");
  const source = readFileSync(from, "utf8");
  const css = `${source}\n@source inline(${JSON.stringify(classes.join(" "))});\n`;
  return (await postcss(plugins).process(css, { from })).root;
}

function maxWidthOf(root: Root, className: string) {
  let found: string | undefined;
  root.walkRules((rule) => {
    if (!rule.selectors.some((s) => s.replace(/\\/g, "") === `.${className}`))
      return;
    rule.walkDecls("max-width", (decl) => {
      found = decl.value;
    });
  });
  return found;
}

function toRem(value: string) {
  const [, amount, unit] = /^([\d.]+)(px|rem)$/.exec(value) ?? [];
  return unit === "px" ? Number(amount) / 16 : Number(amount);
}

describe("Dialog size steps", () => {
  test("every size has a width", () => {
    expect(Object.keys(modalSizeRem).sort()).toEqual(
      Object.keys(modalSizes).sort(),
    );
  });

  test.each(REPLACED)("maxWidth %s is the width of size %s", (inline, size) => {
    expect(toRem(inline)).toBe(modalSizeRem[size]);
  });

  test("each size's class compiles to its width", async () => {
    const sizes = Object.keys(modalSizes) as DialogSize[];
    const root = await compile(sizes.map((size) => modalSizes[size]));

    for (const size of sizes)
      expect(maxWidthOf(root, modalSizes[size]), size).toBe(
        `${modalSizeRem[size]}rem`,
      );
  });
});
