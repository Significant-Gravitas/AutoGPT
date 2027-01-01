import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import type { ComponentType } from "react";
import { expect, it, vi } from "vitest";

import {
  expectToRest,
  loadWithReducedMotion,
} from "@/tests/integrations/reduced-motion";

const isReduced = vi.hoisted(() => ({ current: false }));
vi.mock("framer-motion", async (importOriginal) => ({
  ...(await importOriginal<typeof import("framer-motion")>()),
  useReducedMotion: () => isReduced.current,
}));

// Left out: the staff's and the team's own pages, onboarding, of which the
// server sends a spinner, and shared pages, which need a token. A page that
// waits for its own data on the server can't be rendered here.
const LEFT_OUT = /\/(admin\/[^/]+|dev|styleguide|onboarding|share)\//;
const APP = path.resolve(import.meta.dirname, "../../../app");
const pages = readdirSync(APP, { recursive: true, encoding: "utf8" }).filter(
  (file) =>
    /\/(page|layout)\.tsx$/.test(file) &&
    !LEFT_OUT.test(file) &&
    !/export default async /.test(readFileSync(path.join(APP, file), "utf8")),
);

// The server sends these with something hidden, blurred or moved. Not finding
// them, or nothing in them, means that this file looks at nothing.
const MOVING = [
  "(platform)/admin/layout.tsx",
  "(platform)/artifacts/page.tsx",
  "(platform)/settings/api-keys/page.tsx",
  "(platform)/settings/layout.tsx",
  "(public)/tour/chat/page.tsx",
];

// Read without waiting, as `use` does with one it has seen before.
const params = Object.assign(Promise.resolve({}), {
  status: "fulfilled",
  value: {},
});

it("finds the pages that move", () => {
  expect(pages).toEqual(expect.arrayContaining(MOVING));
});

it.each(pages)("%s comes to rest with reduced motion", async (file) => {
  const { default: Page }: { default: ComponentType<object> } = await import(
    /* @vite-ignore */ path.join(APP, file)
  );
  const { sent, container } = await loadWithReducedMotion(
    <Page {...{ params, searchParams: params }} />,
    isReduced,
  );
  if (MOVING.includes(file)) expect(sent).not.toEqual([]);
  if (sent.length > 0) await expectToRest(container);
});
