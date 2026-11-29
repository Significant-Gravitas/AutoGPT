// @vitest-environment node
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { expect, test } from "vitest";

// patches/next@15.5.28.patch backports facebook/react#35494 into the react-dom
// Next vendors (#16925). Without it, when a host element's child suspends
// while the App Router hydrates and resolves in the next microtask, React
// replays the element with its hydration cursor already inside it: the replay
// claims the element's own first child, throws error #418, and React renders
// the whole page again in the browser. On the App Router that child is the
// root layout's page, an element of the RSC payload, while a client chunk it
// references is still loading.
//
// The fixture hydrates in a process of its own: Next's React picks its
// production or development build from NODE_ENV when it is first loaded.
const FIXTURE = fileURLToPath(
  new URL("./fixtures/hydrate-suspended-host.mjs", import.meta.url),
);

function hydrate(build: "production" | "development") {
  const output = execFileSync(process.execPath, [FIXTURE], {
    env: { ...process.env, NODE_ENV: build },
    stdio: ["ignore", "pipe", "pipe"],
    timeout: 60_000,
  });
  return JSON.parse(output.toString()) as {
    committed: boolean;
    recovered: string[];
  };
}

test.each(["production", "development"] as const)(
  "Next's React hydrates an element whose child suspends and resolves at once, in its %s build",
  (build) => {
    const { committed, recovered } = hydrate(build);

    expect(committed, "the page should have hydrated").toBe(true);
    expect(
      recovered,
      "React threw the server's HTML away: is the facebook/react#35494 backport in patches/next@15.5.28.patch applied?",
    ).toEqual([]);
  },
);
