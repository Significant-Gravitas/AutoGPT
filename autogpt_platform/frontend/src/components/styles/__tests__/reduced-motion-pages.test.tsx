import { readdirSync } from "node:fs";
import path from "node:path";
import type { ComponentType } from "react";
import { expect, it, vi } from "vitest";

import SearchPage from "@/app/(platform)/marketplace/search/page";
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
// server sends a spinner, and shared pages, which need a token. The builder is
// the biggest to load, and its canvas exists in the browser only.
const LEFT_OUT = /\/(admin\/[^/]+|build|dev|styleguide|onboarding|share)\//;
const APP = path.resolve(import.meta.dirname, "../../../app");
// The slash before the name leaves the root's own page and layout out as well.
const pages = readdirSync(APP, { recursive: true, encoding: "utf8" }).filter(
  (file) => /\/(page|layout)\.tsx$/.test(file) && !LEFT_OUT.test(file),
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

it("renders what a page shows, also one that reads its params", () => {
  const { container } = loadWithReducedMotion(
    <SearchPage searchParams={params} />,
    isReduced,
  );
  // As on the server: the results are still to come.
  const { length } = container.querySelectorAll('[data-slot="skeleton"]');
  expect(length).toBeGreaterThan(0);
});

it("finds the pages that move", () => {
  expect(pages).toEqual(expect.arrayContaining(MOVING));
});

// The first to load a big page compiles all of it, on a slow machine for longer
// than a test may take otherwise.
const LOADING_TIME_MS = 60_000;

it.for(pages)(
  "%s comes to rest with reduced motion",
  { timeout: LOADING_TIME_MS },
  async (file, { skip }) => {
    const { default: Page }: { default: ComponentType<object> } = await import(
      /* @vite-ignore */ path.join(APP, file)
    );
    // It waits for its own data on the server, which can't be rendered here.
    if (Page.constructor.name === "AsyncFunction") skip();
    const { sent, container } = loadWithReducedMotion(
      <Page {...{ params, searchParams: params }} />,
      isReduced,
    );
    if (MOVING.includes(file)) expect(sent).not.toEqual([]);
    await expectToRest(container);
  },
);
