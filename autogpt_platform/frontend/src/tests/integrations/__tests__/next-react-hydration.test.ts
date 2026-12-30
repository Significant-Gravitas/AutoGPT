// @vitest-environment node
import { execFile } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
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
// A hydration that never commits ends the fixture here, before the test's own
// timeout, so the failure says what hung. The fixture takes well under a
// second, so this leaves a paused CI runner plenty of room.
const HYDRATION_TIMEOUT_MS = 60_000;

const run = promisify(execFile);

async function hydrate(build: "production" | "development") {
  try {
    const { stdout } = await run(process.execPath, [FIXTURE], {
      env: { ...process.env, NODE_ENV: build },
      timeout: HYDRATION_TIMEOUT_MS,
    });
    return JSON.parse(stdout) as { recovered: string[] };
  } catch (error) {
    const { killed, stderr } = error as { killed?: boolean; stderr?: string };
    throw new Error(
      killed
        ? `the ${build} hydration fixture never committed within ${HYDRATION_TIMEOUT_MS / 1000} s`
        : `the ${build} hydration fixture failed: ${String(error)}\n${stderr ?? ""}`,
    );
  }
}

test.each(["production", "development"] as const)(
  "Next's React hydrates an element whose child suspends and resolves at once, in its %s build",
  async (build) => {
    const { recovered } = await hydrate(build);

    expect(
      recovered,
      "React threw the server's HTML away: is the facebook/react#35494 backport in patches/next@15.5.28.patch applied?",
    ).toEqual([]);
  },
  HYDRATION_TIMEOUT_MS + 15_000,
);

test("every react-dom client build Next vendors puts the hydration cursor back before it replays a host component", () => {
  // The test above hydrates the stable channel's client build. The backport
  // is in every client build (both channels; client, profiling and
  // unstable_testing), and a regenerated patch could drop one of them.
  const compiled = join(
    dirname(createRequire(import.meta.url).resolve("next/package.json")),
    "dist/compiled",
  );
  // The host component's replay branch, in the development and production
  // builds alike. The fix either calls the backported function there or, in
  // React's own builds since 19.3, inlines it.
  const replayBranch =
    /case 5:\s*resetHooksOnUnwind\((\w+)\);([\s\S]*?)default:/;
  const builds = readdirSync(compiled)
    .filter((dir) => dir.startsWith("react-dom"))
    .flatMap((dir) =>
      readdirSync(join(compiled, dir, "cjs"))
        .filter((file) => file.endsWith(".js"))
        .map((file) => `${dir}/cjs/${file}`),
    )
    .map((path) => ({
      path,
      source: readFileSync(join(compiled, path), "utf8"),
    }))
    .filter(({ source }) =>
      source.includes("function replaySuspendedUnitOfWork("),
    );

  const unfixed = builds
    .filter(({ source }) => {
      const branch = replayBranch.exec(source);
      if (!branch) return true;
      const [, fiber, body] = branch;
      return (
        !body.includes(`popHydrationStateOnInterruptedWork(${fiber})`) &&
        !body.includes("nextHydratableInstance = fiber.stateNode")
      );
    })
    .map(({ path }) => path);

  expect(
    builds.length,
    "found no react-dom client build in Next",
  ).toBeGreaterThan(0);
  expect(
    unfixed,
    "these builds replay a host component without putting the hydration cursor back (facebook/react#35494)",
  ).toEqual([]);
});
