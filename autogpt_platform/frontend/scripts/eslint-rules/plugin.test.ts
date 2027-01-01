// @vitest-environment node
import { readFileSync } from "node:fs";
import path from "node:path";
import { RuleTester } from "oxlint/plugins-dev";
import { describe, it } from "vitest";
import plugin, { MANUAL_MEMO_BASELINE_FILE } from "./plugin.mjs";

RuleTester.describe = describe;
RuleTester.it = it;

type TesterRule = Parameters<RuleTester["run"]>[1];

const FRONTEND_ROOT = path.resolve(__dirname, "../..");
const COPILOT_FILE = "src/app/(platform)/copilot/Fixture.tsx";

const tester = new RuleTester({
  cwd: FRONTEND_ROOT,
  languageOptions: { sourceType: "module" },
});

tester.run(
  "no-hookless-use-function",
  plugin.rules["no-hookless-use-function"] as unknown as TesterRule,
  {
    valid: [
      "function useCount() { const [count] = useState(0); return count; }",
      "export const useTheme = () => React.useContext(ThemeContext);",
      "function useSession(promise) { return use(promise); }",
      "function useRow() { return useOtherHook(); }",
      // Not hook-named, so the rule has nothing to say.
      "function formatCount(count) { return String(count); }",
      "function user() { return 1; }",
      "const useStore = create(() => ({}));",
      // Hook-named on purpose and kept out of the compiler.
      'function useReadEveryRender(read) { "use no memo"; return read(); }',
    ],
    invalid: [
      {
        code: "export function useLabel(count) { return `${count} items`; }",
        errors: [{ message: /`useLabel` calls no hook/ }],
      },
      {
        code: "const useLabel = (count) => String(count);",
        errors: [{ message: /`useLabel` calls no hook/ }],
      },
      {
        code: "const useLabel = function (count) { return String(count); };",
        errors: [{ message: /`useLabel` calls no hook/ }],
      },
      {
        // A hook called inside a nested callback belongs to that callback.
        code: "function useLater() { return () => useState(0); }",
        errors: [{ message: /`useLater` calls no hook/ }],
      },
    ],
  },
);

const [baselineFile, baselineCount] = Object.entries(
  JSON.parse(readFileSync(MANUAL_MEMO_BASELINE_FILE, "utf8")) as Record<
    string,
    number
  >,
)[0];

function useMemoCalls(count: number) {
  return Array.from(
    { length: count },
    (_, index) => `const value${index} = useMemo(() => ${index}, []);`,
  ).join("\n");
}

const importMemo = `import { memo, useCallback, useMemo } from "react";\n`;

tester.run(
  "no-manual-memo",
  plugin.rules["no-manual-memo"] as unknown as TesterRule,
  {
    valid: [
      { code: "function Row() { return null; }", filename: COPILOT_FILE },
      {
        code: `${importMemo}// memo-boundary: one row per message; the transcript re-renders on every token.\nexport const Row = memo(function Row() { return null; });`,
        filename: COPILOT_FILE,
      },
      {
        // Only React's memo APIs count, not a local function with the name.
        code: "function useMemo(fn) { return fn(); }\nuseMemo(() => 1);",
        filename: COPILOT_FILE,
      },
      {
        // A file written before the compiler keeps its existing count.
        code: `${importMemo}${useMemoCalls(baselineCount)}`,
        filename: baselineFile,
      },
    ],
    invalid: [
      {
        code: `${importMemo}const value = useMemo(() => 1, []);`,
        filename: COPILOT_FILE,
        errors: [{ message: /`useMemo` is not needed here/ }],
      },
      {
        code: `${importMemo}const onClick = useCallback(() => {}, []);`,
        filename: COPILOT_FILE,
        errors: [{ message: /`useCallback` is not needed here/ }],
      },
      {
        code: `import * as React from "react";\nconst value = React.useMemo(() => 1, []);`,
        filename: COPILOT_FILE,
        errors: [{ message: /`useMemo` is not needed here/ }],
      },
      {
        code: `import { useMemo as memoise } from "react";\nconst value = memoise(() => 1, []);`,
        filename: COPILOT_FILE,
        errors: [{ message: /`useMemo` is not needed here/ }],
      },
      {
        code: `${importMemo}export const Row = memo(function Row() { return null; });`,
        filename: COPILOT_FILE,
        errors: [{ message: /memo-boundary/ }],
      },
      {
        // The comment belongs to the outer function, not to the memo() call.
        code: `${importMemo}// memo-boundary: one row per message.\nexport function makeRow() {\n  return memo(function Row() { return null; });\n}`,
        filename: COPILOT_FILE,
        errors: [{ message: /memo-boundary/ }],
      },
      {
        code: `function Row() {\n  "use no memo";\n  return null;\n}`,
        filename: COPILOT_FILE,
        errors: [{ message: /"use no memo" overrides/ }],
      },
      {
        code: `"use memo";\nexport function Row() { return null; }`,
        filename: COPILOT_FILE,
        errors: [{ message: /"use memo" overrides/ }],
      },
      {
        code: `${importMemo}${useMemoCalls(baselineCount + 1)}`,
        filename: baselineFile,
        errors: Array.from({ length: baselineCount + 1 }, () => ({
          message: new RegExp(
            `allowed ${baselineCount} existing manual memo call\\(s\\) and now has ${baselineCount + 1}`,
          ),
        })),
      },
      {
        code: `${importMemo}${useMemoCalls(baselineCount - 1)}`,
        filename: baselineFile,
        errors: [{ message: /Lower its entry/ }],
      },
    ],
  },
);

tester.run(
  "no-is-visible-timeout",
  plugin.rules["no-is-visible-timeout"] as unknown as TesterRule,
  {
    valid: [
      "async function f(dialog) { if (await dialog.isVisible()) await dialog.click(); }",
      'async function f(dialog) { await dialog.waitFor({ state: "visible", timeout: 5000 }); }',
      "async function f(dialog) { await expect(dialog).toBeVisible({ timeout: 5000 }); }",
      "async function f(dialog) { await expect(dialog).toBeHidden({ timeout: 5000 }); }",
      // These wait for the element, so their timeout is real.
      "async function f(button) { return button.isEnabled({ timeout: 5000 }); }",
      "async function f(box) { return box.isChecked({ timeout: 5000 }); }",
      // A helper of our own with the name, called as a function.
      "async function f(el) { await isVisible(el, { timeout: 5000 }); }",
      "async function f(page) { return page.isVisible('#run', { strict: true }); }",
    ],
    invalid: [
      {
        code: "async function f(dialog) { if (await dialog.isVisible({ timeout: 5000 })) await dialog.click(); }",
        errors: [
          {
            message:
              /`isVisible\(\)` answers at once.*waitFor\(\{ state: "visible", timeout \}\).*toBeVisible\(\)/,
          },
        ],
      },
      {
        code: "async function f(toast) { return toast.isHidden({ timeout: 500 }); }",
        errors: [
          {
            message:
              /`isHidden\(\)` answers at once.*waitFor\(\{ state: "hidden", timeout \}\).*toBeHidden\(\)/,
          },
        ],
      },
      {
        code: "async function f(row) { return row.isVisible({ timeout: 5000 }).catch(() => false); }",
        errors: [{ message: /answers at once/ }],
      },
      {
        code: "async function f(page, timeout) { return page.locator('h1').first().isVisible({ timeout }); }",
        errors: [{ message: /answers at once/ }],
      },
      {
        code: "async function f(page) { return page.isVisible('#run', { strict: true, timeout: 100 }); }",
        errors: [{ message: /answers at once/ }],
      },
      {
        code: "async function f(frame) { return frame.isHidden('#run', { 'timeout': 100 }); }",
        errors: [{ message: /answers at once/ }],
      },
      {
        code: "async function f(dialog) { return dialog?.isVisible({ timeout: 100 }); }",
        errors: [{ message: /answers at once/ }],
      },
      {
        code: "async function f(dialog) { return dialog['isVisible']({ timeout: 100 }); }",
        errors: [{ message: /answers at once/ }],
      },
    ],
  },
);

tester.run(
  "no-networkidle",
  plugin.rules["no-networkidle"] as unknown as TesterRule,
  {
    valid: [
      'async function open(page) { await page.waitForLoadState("domcontentloaded"); }',
      'async function open(page) { await page.getByTestId("store-card").waitFor(); }',
      "async function open(page, state) { await page.waitForLoadState(`${state}`); }",
    ],
    invalid: [
      {
        code: 'async function open(page) { await page.waitForLoadState("networkidle"); }',
        errors: [{ message: /ready signal/ }],
      },
      {
        code: 'async function open(page) { await page.goto("/", { waitUntil: "networkidle" }); }',
        errors: [{ message: /ready signal/ }],
      },
      {
        code: "async function open(page) { await page.waitForLoadState(`networkidle`); }",
        errors: [{ message: /ready signal/ }],
      },
      {
        code: "async function open(page) { await page.waitForLoadState(String.raw`networkidle`); }",
        errors: [{ message: /ready signal/ }],
      },
    ],
  },
);

const MESSAGE = "const message = toast({ onClick: () => message.dismiss() });";

function inCase(last: string) {
  return `async function say(kind, x) { switch (kind) { case "a": go(); return; case "b": ${last} } }`;
}

tester.run(
  "no-self-reference-in-case",
  plugin.rules["no-self-reference-in-case"] as unknown as TesterRule,
  {
    valid: [
      inCase(`{ ${MESSAGE} return; }`),
      inCase(`{ ${MESSAGE} return message; }`),
      inCase(`{ ${MESSAGE} throw new Error(); }`),
      inCase(`{ ${MESSAGE} } return;`),
      inCase(`if (x) { ${MESSAGE} return; }`),
      // No reference to itself.
      inCase(`{ toast({ id: "key", onClick: () => dismiss("key") }); }`),
      inCase("{ const message = go(); later(() => message.dismiss()); }"),
      inCase("{ const call = calls.find((call) => call.id === x); go(call); }"),
      inCase("{ const message = { message: go() }; later(message); }"),
      // A function that calls itself, and one that the minifier leaves alone.
      inCase("{ const tick = () => later(tick); tick(); }"),
      inCase("{ var message = toast(() => message.dismiss()); }"),
      // In no case, or in a function of its own there.
      `function say() { ${MESSAGE} }`,
      `function say(kind) { if (kind === "b") { ${MESSAGE} } }`,
      inCase(`later(() => { ${MESSAGE} });`),
    ],
    invalid: [
      `{ ${MESSAGE} }`,
      `{ ${MESSAGE} break; }`,
      `{ ${MESSAGE} } break;`,
      MESSAGE,
      `if (x) { ${MESSAGE} }`,
      "{ let message = await toast(() => message.dismiss()); }",
      "{ const { message } = toast(() => message.dismiss()); }",
      "{ const other = go(), message = new Toast(() => message.dismiss()); }",
      // Not the last one, as long as the next does something.
      `{ ${MESSAGE} break; } default: break;`,
      `{ ${MESSAGE} break; } case "c": go();`,
      // The return belongs to the case around the inner switch.
      `switch (x) { case 1: go(); break; case 2: { ${MESSAGE} } } return;`,
    ].map((last) => ({
      code: inCase(last),
      errors: [{ message: /`message` refers to itself.*`return`.*`break`/ }],
    })),
  },
);
