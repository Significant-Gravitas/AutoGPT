import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import tsconfigPaths from "vite-tsconfig-paths";

export default defineConfig({
  plugins: [tsconfigPaths(), react()],
  test: {
    environment: "happy-dom",
    // Avoid Vitest 4's console RPC teardown race; CI still prints stdout/stderr.
    disableConsoleIntercept: process.env.CI === "true",
    // Every machine runs the tests in UTC, as CI does. A fixture such as
    // "2099-10-12T00:00:00Z" reads back as Oct 11 in Chicago, so a test that
    // checks the date passed on CI and failed elsewhere. A test about a time
    // zone sets process.env.TZ itself, as date-input.test.tsx does.
    env: { TZ: "UTC" },
    // Any test that mounts a real-URL iframe (desktop-stream, YouTube embeds) must not have
    // happy-dom actually fetch it: vitest teardown cuts the socket mid-connect and the resulting
    // ECANCELED/AbortError/NetworkError reads as a test failure (#16544).
    environmentOptions: {
      happyDOM: {
        settings: {
          navigation: {
            disableChildFrameNavigation: true,
          },
        },
      },
    },
    include: [
      "src/**/*.test.tsx",
      "src/**/*.test.ts",
      "scripts/**/*.test.ts",
      "scripts/**/*.test.tsx",
    ],
    setupFiles: ["./src/tests/integrations/vitest.setup.tsx"],
    // Confirm flows that take 3-4.5 s on a CI runner timed out at 5.3 s against
    // the 5 s default (#15963); 15 s matches the streaming tests' own limit.
    testTimeout: 15_000,
    coverage: {
      provider: "v8",
      reporter: ["text", "cobertura"],
      reportsDirectory: "./coverage",
      include: ["src/**/*.{ts,tsx}"],
      exclude: [
        "src/**/*.test.{ts,tsx}",
        "src/**/*.stories.{ts,tsx}",
        "src/playwright/**",
        "src/tests/**",
      ],
    },
  },
});
