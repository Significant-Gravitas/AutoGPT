import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Rule } from "eslint";

// ESLint-compatible rules that oxlint loads as a JS plugin (.oxlintrc.json).
// Node strips the types when oxlint imports this file, so it stays one
// self-contained module: no relative imports, no TypeScript-only syntax.

type Node = Rule.Node;

const FRONTEND_ROOT = fileURLToPath(new URL("../..", import.meta.url));
const HOOK_NAME = /^use[A-Z0-9]/;
const MEMO_APIS = new Set(["useMemo", "useCallback", "memo"]);
const MEMO_DIRECTIVES = new Set(["use memo", "use no memo"]);
const MEMO_BOUNDARY_COMMENT = /^\s*memo-boundary:\s*\S/;
const FUNCTION_TYPES = new Set([
  "FunctionDeclaration",
  "FunctionExpression",
  "ArrowFunctionExpression",
]);

export const MANUAL_MEMO_BASELINE_FILE = fileURLToPath(
  new URL("./manual-memo-baseline.json", import.meta.url),
);

function readManualMemoBaseline(): Record<string, number> {
  return JSON.parse(readFileSync(MANUAL_MEMO_BASELINE_FILE, "utf8"));
}

function relativeToFrontend(filename: string) {
  return path.relative(FRONTEND_ROOT, filename).split(path.sep).join("/");
}

function calleeName(callee: Node) {
  if (callee.type === "Identifier") return callee.name;
  if (
    callee.type === "MemberExpression" &&
    !callee.computed &&
    callee.property.type === "Identifier"
  )
    return callee.property.name;
  return null;
}

function isHookName(name: string | null) {
  return name === "use" || (name !== null && HOOK_NAME.test(name));
}

function hasDirective(fn: Node, directive: string) {
  if (
    fn.type !== "FunctionDeclaration" &&
    fn.type !== "FunctionExpression" &&
    fn.type !== "ArrowFunctionExpression"
  )
    return false;
  if (fn.body.type !== "BlockStatement") return false;
  return fn.body.body.some(
    (statement) =>
      (statement as { directive?: string }).directive === directive,
  );
}

function functionName(node: Node) {
  if (node.type === "FunctionDeclaration") return node.id?.name ?? null;
  if (node.type === "FunctionExpression" && node.id) return node.id.name;
  const parent = node.parent;
  if (parent?.type === "VariableDeclarator" && parent.id.type === "Identifier")
    return parent.id.name;
  return null;
}

/**
 * A `use*` function that calls no hook is compiled by the React Compiler as
 * a plain function, so nothing it returns is memoised. Hook calls inside a
 * nested function belong to that function, not to the outer one. A function
 * that says "use no memo" is hook-named on purpose (its callers must not
 * cache the call), so it is left alone.
 */
const noHooklessUseFunction: Rule.RuleModule = {
  meta: {
    type: "problem",
    docs: { description: "Disallow `use*` functions that call no hook" },
    schema: [],
  },
  create(context) {
    const frames: { name: string | null; callsHook: boolean }[] = [];

    function enter(node: Node) {
      frames.push({
        name: functionName(node),
        callsHook: hasDirective(node, "use no memo"),
      });
    }

    function exit(node: Node) {
      const frame = frames.pop();
      if (!frame?.name || !HOOK_NAME.test(frame.name) || frame.callsHook)
        return;
      context.report({
        node,
        message: `\`${frame.name}\` calls no hook, so the React Compiler treats it as a plain function and memoises nothing it returns. Call a hook in it or drop the \`use\` prefix.`,
      });
    }

    return {
      FunctionDeclaration: enter,
      FunctionExpression: enter,
      ArrowFunctionExpression: enter,
      "FunctionDeclaration:exit": exit,
      "FunctionExpression:exit": exit,
      "ArrowFunctionExpression:exit": exit,
      CallExpression(node) {
        const frame = frames[frames.length - 1];
        if (frame && isHookName(calleeName(node.callee as Node)))
          frame.callsHook = true;
      },
    };
  },
};

function hasMemoBoundaryComment(
  context: Rule.RuleContext,
  node: Node,
): boolean {
  // From the call up to its statement, so a comment above an enclosing
  // function does not count for a memo() inside it.
  let current: Node | null = node;
  while (current && current.type !== "Program") {
    const comments = context.sourceCode.getCommentsBefore(current);
    if (comments.some((comment) => MEMO_BOUNDARY_COMMENT.test(comment.value)))
      return true;
    if (FUNCTION_TYPES.has(current.parent?.type ?? "")) return false;
    current = current.parent;
  }
  return false;
}

/**
 * The React Compiler memoises the folders it compiles, so hand-written
 * `useMemo`/`useCallback` there only adds noise, and the `"use memo"` /
 * `"use no memo"` directives opt a function in or out behind the compiler's
 * back. `memo()` stays for list-row boundaries, marked with a
 * `// memo-boundary: <why>` comment. Files written before the compiler keep
 * their existing count (manual-memo-baseline.json), which can only go down.
 */
const noManualMemo: Rule.RuleModule = {
  meta: {
    type: "problem",
    docs: { description: "Disallow manual memoisation in compiled folders" },
    schema: [],
  },
  create(context) {
    const reactLocals = new Map<string, string>();
    const reactNamespaces = new Set(["React"]);
    const calls: { node: Node; callee: Node }[] = [];

    function memoApi(callee: Node) {
      if (callee.type === "Identifier") return reactLocals.get(callee.name);
      if (
        callee.type === "MemberExpression" &&
        !callee.computed &&
        callee.object.type === "Identifier" &&
        reactNamespaces.has(callee.object.name) &&
        callee.property.type === "Identifier" &&
        MEMO_APIS.has(callee.property.name)
      )
        return callee.property.name;
      return undefined;
    }

    return {
      ImportDeclaration(node) {
        if (node.source.value !== "react") return;
        for (const specifier of node.specifiers) {
          if (specifier.type !== "ImportSpecifier") {
            reactNamespaces.add(specifier.local.name);
            continue;
          }
          const imported =
            specifier.imported.type === "Identifier"
              ? specifier.imported.name
              : String(specifier.imported.value);
          if (MEMO_APIS.has(imported))
            reactLocals.set(specifier.local.name, imported);
        }
      },
      ExpressionStatement(node) {
        const directive = (node as { directive?: string }).directive;
        if (!directive || !MEMO_DIRECTIVES.has(directive)) return;
        context.report({
          node,
          message: `"${directive}" overrides the React Compiler's own choice; fix what makes it bail out instead.`,
        });
      },
      CallExpression(node) {
        calls.push({ node, callee: node.callee as Node });
      },
      "Program:exit"(program) {
        const manual = calls.flatMap(({ node, callee }) => {
          const api = memoApi(callee);
          if (!api) return [];
          if (api === "memo" && hasMemoBoundaryComment(context, node))
            return [];
          return [{ node, api }];
        });
        const file = relativeToFrontend(context.filename);
        const allowed = readManualMemoBaseline()[file] ?? 0;
        if (manual.length < allowed) {
          context.report({
            node: program,
            message: `This file has ${manual.length} manual memo call(s) but manual-memo-baseline.json allows ${allowed}. Lower its entry to ${manual.length} (or delete it at 0) so the count cannot grow back.`,
          });
          return;
        }
        if (manual.length === allowed) return;
        for (const { node, api } of manual) {
          context.report({
            node,
            message:
              api === "memo"
                ? "The React Compiler memoises this folder. Keep `memo()` only at a list-row boundary, with a `// memo-boundary: <why>` comment above it."
                : `The React Compiler memoises this folder, so \`${api}\` is not needed here.${allowed > 0 ? ` This file is allowed ${allowed} existing manual memo call(s) and now has ${manual.length}.` : ""}`,
          });
        }
      },
    };
  },
};

/**
 * Playwright's `networkidle` waits until no request has been open for 500 ms,
 * so one request that never finishes (a stalled image, a poll) holds the wait
 * until the test's whole budget is gone, and the failure names the wait
 * rather than the request.
 */
const noNetworkIdle: Rule.RuleModule = {
  meta: {
    type: "problem",
    docs: { description: "Disallow Playwright's networkidle waits" },
    schema: [],
  },
  create(context) {
    function report(node: Node) {
      context.report({
        node,
        message:
          "Don't wait for the network to go idle: one open request holds it until the test times out. Wait for the page's own ready signal instead, such as a visible element or the response it renders from.",
      });
    }
    return {
      Literal(node) {
        if (node.value === "networkidle") report(node);
      },
      TemplateLiteral(node) {
        if (
          node.expressions.length === 0 &&
          node.quasis[0]?.value.cooked === "networkidle"
        )
          report(node);
      },
    };
  },
};

// Each check, and the state its wait would name.
const INSTANT_CHECKS = new Map([
  ["isVisible", "visible"],
  ["isHidden", "hidden"],
]);

function memberName(callee: Node) {
  if (callee.type !== "MemberExpression") return null;
  if (!callee.computed && callee.property.type === "Identifier")
    return callee.property.name;
  if (callee.property.type === "Literal") return String(callee.property.value);
  return null;
}

function propertyName(property: Node) {
  if (property.type !== "Property" || property.computed) return null;
  if (property.key.type === "Identifier") return property.key.name;
  if (property.key.type === "Literal") return String(property.key.value);
  return null;
}

/**
 * Playwright's isVisible() and isHidden() answer at once and ignore a
 * `timeout` (it's deprecated in their types), so a check written as a wait
 * misses whatever shows a moment later. A run dialog that opened after the
 * check left a journey waiting on a run that never started.
 */
const noIsVisibleTimeout: Rule.RuleModule = {
  meta: {
    type: "problem",
    docs: {
      description:
        "Disallow a timeout on Playwright's isVisible() and isHidden(), which ignore it",
    },
    schema: [],
  },
  create(context) {
    return {
      CallExpression(node) {
        const method = memberName(node.callee as Node);
        const state = method ? INSTANT_CHECKS.get(method) : undefined;
        if (!method || !state) return;
        const expectation = state === "visible" ? "toBeVisible" : "toBeHidden";
        for (const argument of node.arguments) {
          if (argument.type !== "ObjectExpression") continue;
          for (const property of argument.properties) {
            if (propertyName(property as Node) !== "timeout") continue;
            context.report({
              node: property as Node,
              message: `\`${method}()\` answers at once: Playwright ignores its \`timeout\`. To wait, use \`locator.waitFor({ state: "${state}", timeout })\` or \`expect(locator).${expectation}()\`; to check right now, drop the \`timeout\`.`,
            });
          }
        }
      },
    };
  },
};

const DOES_SOMETHING = new Set([
  "AssignmentExpression",
  "AwaitExpression",
  "CallExpression",
  "ContinueStatement",
  "ImportExpression",
  "NewExpression",
  "ReturnStatement",
  "TaggedTemplateExpression",
  "ThrowStatement",
  "UpdateExpression",
  "YieldExpression",
]);

/** Whether `node` has any effect, or leaves the case for good: `break`, an empty
 *  block or a function that is only declared don't. */
function doesSomething(node: unknown): boolean {
  if (Array.isArray(node)) return node.some(doesSomething);
  if (typeof node !== "object" || node === null || !("type" in node))
    return false;
  if (FUNCTION_TYPES.has(String(node.type))) return false;
  if (DOES_SOMETHING.has(String(node.type))) return true;
  return Object.entries(node).some(
    ([key, child]) => key !== "parent" && doesSomething(child),
  );
}

/** The `const` or `let` that `statement` ends with, if it does. */
function finalDeclaration(statement: Node): Node | null {
  switch (statement.type) {
    case "VariableDeclaration":
      return statement.kind === "var" ? null : statement;
    case "BlockStatement":
      return finalDeclarationOf(statement.body as Node[]);
    case "LabeledStatement":
      return finalDeclaration(statement.body as Node);
    case "IfStatement":
      return (
        finalDeclaration(statement.consequent as Node) ??
        (statement.alternate
          ? finalDeclaration(statement.alternate as Node)
          : null)
      );
    default:
      return null;
  }
}

/** What follows it and does nothing is passed over, as the minifier does. */
function finalDeclarationOf(statements: Node[]): Node | null {
  for (const statement of [...statements].reverse()) {
    const declaration = finalDeclaration(statement);
    if (declaration) return declaration;
    if (doesSomething(statement)) return null;
  }
  return null;
}

/**
 * The minifier of Next 15.5.28 (SWC) can drop a switch case that ends with a
 * declaration, with all it does: when nothing but empty cases follow and one of
 * the case's variables is used in a declaration there, its own included, as in
 * `const message = toast({ onClick: () => message.dismiss() })`. Tests run the
 * code unminified and pass. What exactly is dropped is the minifier's affair,
 * so every such ending is named. Drop this rule once it keeps them.
 */
const noCaseEndingInDeclaration: Rule.RuleModule = {
  meta: {
    type: "problem",
    docs: {
      description: "Disallow a switch case that ends with a declaration",
    },
    schema: [],
  },
  create(context) {
    return {
      SwitchCase(node) {
        const declaration = finalDeclarationOf(node.consequent as Node[]);
        if (!declaration) return;
        context.report({
          node: declaration,
          message:
            "A switch case that ends with a declaration can be gone from the production build, without a word. End it with `return`, or call without keeping the value (close a toast by its `replaceKey`). `break` doesn't help.",
        });
      },
    };
  },
};

const plugin = {
  meta: { name: "autogpt" },
  rules: {
    "no-case-ending-in-declaration": noCaseEndingInDeclaration,
    "no-hookless-use-function": noHooklessUseFunction,
    "no-is-visible-timeout": noIsVisibleTimeout,
    "no-manual-memo": noManualMemo,
    "no-networkidle": noNetworkIdle,
  },
};

export default plugin;
