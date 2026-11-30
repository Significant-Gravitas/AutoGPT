import { server } from "@/mocks/mock-server";
import * as Sentry from "@sentry/nextjs";
import { http, HttpResponse } from "msw";
import { afterAll, expect, it, vi } from "vitest";

// The client bundle runs the browser SDK; Vitest would load the Node one.
vi.mock("@sentry/nextjs", async () => {
  const { createRequire } = await import("node:module");
  const nextjs = createRequire(import.meta.url).resolve(
    "@sentry/nextjs/package.json",
  );
  const react = createRequire(nextjs).resolve("@sentry/react/package.json");
  const browser = createRequire(react).resolve("@sentry/browser/package.json");
  const sdk = await import(
    browser.replace("package.json", "build/npm/esm/prod/index.js")
  );
  return { ...sdk, captureRouterTransitionStart: () => undefined };
});

afterAll(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

it("keeps one Sentry client when the page's scripts run again in its window", async () => {
  server.use(
    http.post("https://o0.ingest.sentry.io/*", () => HttpResponse.json({})),
  );
  // Spied before init, so Sentry's console patch wraps the spy.
  const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
  vi.stubEnv("NEXT_PUBLIC_SENTRY_DSN", "https://public@o0.ingest.sentry.io/0");

  await import("../../instrumentation-client");
  const client = Sentry.getClient();
  expect(client).toBeDefined();

  // A crawler that writes the rendered page back into its own window runs
  // every bundle there again, this file included (BUILDER-9B0).
  vi.resetModules();
  await import("../../instrumentation-client");

  expect(warn).not.toHaveBeenCalledWith(
    expect.stringContaining("was called more than once"),
  );
  expect(Sentry.getClient()).toBe(client);

  await Sentry.close(2000);
});
