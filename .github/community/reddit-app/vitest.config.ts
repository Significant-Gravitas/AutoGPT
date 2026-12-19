import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    // The app logs a JSON line for each decision; show them for failed tests only.
    silent: "passed-only",
  },
});
