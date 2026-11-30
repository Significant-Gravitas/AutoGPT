import * as Sentry from "@sentry/nextjs";
import { afterEach, expect, it, onTestFinished, vi } from "vitest";

// instrumentation-client.ts adds a chunk-reload listener to the window each
// time it runs, and nothing here tests chunk reloads.
vi.mock("@/lib/chunk-load-reload", () => ({
  reloadOnUnhandledChunkLoadError: vi.fn(),
}));

// The client bundle runs the browser SDK; Vitest would load the Node one.
// @sentry/browser isn't our own dependency, so it is resolved, through its
// package exports, from @sentry/react, which depends on it.
vi.mock("@sentry/nextjs", async () => {
  const { createRequire } = await import("node:module");
  const nextjs = createRequire(import.meta.url).resolve(
    "@sentry/nextjs/package.json",
  );
  const react = createRequire(nextjs).resolve("@sentry/react/package.json");
  const sdk = await import(createRequire(react).resolve("@sentry/browser"));
  return { ...sdk, captureRouterTransitionStart: () => undefined };
});

const DSN = "https://public@o0.ingest.sentry.io/0";

afterEach(async () => {
  await Sentry.close(2000);
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

it("keeps one Sentry client when the page's scripts run again in its window", async () => {
  // Spied before init, so Sentry's console patch wraps the spy.
  const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
  vi.stubEnv("NEXT_PUBLIC_SENTRY_DSN", DSN);

  await import("../../instrumentation-client");
  const client = Sentry.getClient();
  expect(client?.getOptions().dsn).toBe(DSN);

  // A crawler that writes the rendered page back into its own window runs
  // every bundle there again, this file included (BUILDER-9B0).
  vi.resetModules();
  await import("../../instrumentation-client");

  expect(warn).not.toHaveBeenCalledWith(
    expect.stringContaining("was called more than once"),
  );
  expect(Sentry.getClient()).toBe(client);
});

it("starts its own client over another script's Sentry client", async () => {
  // Replacing the other client is what the SDK warns about.
  vi.spyOn(console, "warn").mockImplementation(() => undefined);
  const other = Sentry.init({
    dsn: "https://other@o1.ingest.sentry.io/1",
    defaultIntegrations: false,
  });
  onTestFinished(async () => {
    await other?.close(2000);
  });
  vi.stubEnv("NEXT_PUBLIC_SENTRY_DSN", DSN);

  vi.resetModules();
  await import("../../instrumentation-client");

  const client = Sentry.getClient();
  expect(client).not.toBe(other);
  expect(client?.getOptions().dsn).toBe(DSN);
  expect(client?.getOptions().beforeSend).toBeTypeOf("function");
});
