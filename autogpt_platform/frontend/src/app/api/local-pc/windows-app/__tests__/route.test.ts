import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  WINDOWS_APP_CACHE_CONTROL,
  WINDOWS_APP_LOOK_TIMEOUT_MS,
} from "../helpers";
import { GET } from "../route";

const RELEASES = "https://github.com/Significant-Gravitas/AutoGPT/releases";
const FILE = "AutoGPTLocalPC-win-x64-Setup.exe";
const NEWEST = `${RELEASES}/latest/download/${FILE}`;
const OF_THE_RELEASE = `${RELEASES}/download/autogpt-platform-beta-v0.12.3/${FILE}`;

// An upstream that never answers, only giving up when the request is aborted.
const STALL = Symbol("stall");

function answer(status: number, location?: string) {
  return new Response(null, {
    status,
    headers: location ? { location } : undefined,
  });
}

type Answers = Record<string, Response | Error | typeof STALL>;

function serve(addresses: Answers) {
  return vi.spyOn(global, "fetch").mockImplementation(async (input, init) => {
    const reply = addresses[String(input)];
    if (reply === undefined) throw new Error(`Unexpected fetch ${input}`);
    if (reply === STALL) {
      return new Promise<Response>((_, reject) =>
        init?.signal?.addEventListener("abort", () =>
          reject(init.signal?.reason),
        ),
      );
    }
    if (reply instanceof Error) throw reply;
    return reply.clone();
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("GET /api/local-pc/windows-app", () => {
  it("gives the release's own address when the newest release has the app", async () => {
    serve({
      [NEWEST]: answer(302, OF_THE_RELEASE),
      [OF_THE_RELEASE]: answer(
        302,
        "https://release-assets.githubusercontent.com/github-production-release-asset/1",
      ),
    });

    const response = await GET();

    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      state: "available",
      url: OF_THE_RELEASE,
    });
  });

  it("says not yet when the newest release has no Windows app", async () => {
    serve({
      [NEWEST]: answer(302, OF_THE_RELEASE),
      [OF_THE_RELEASE]: answer(404),
    });

    expect(await (await GET()).json()).toEqual({ state: "not-yet" });
  });

  it("asks with HEAD and follows no redirect, so the file is never fetched", async () => {
    const fetchSpy = serve({
      [NEWEST]: answer(302, OF_THE_RELEASE),
      [OF_THE_RELEASE]: answer(302, "https://storage.example.com/the-file"),
    });

    await GET();

    expect(fetchSpy.mock.calls.map(([address]) => address)).toEqual([
      NEWEST,
      OF_THE_RELEASE,
    ]);
    for (const [, init] of fetchSpy.mock.calls) {
      expect(init).toMatchObject({ method: "HEAD", redirect: "manual" });
    }
  });

  it("lets an answer be kept for a minute, by a browser and by a shared cache", async () => {
    serve({
      [NEWEST]: answer(302, OF_THE_RELEASE),
      [OF_THE_RELEASE]: answer(404),
    });

    const response = await GET();

    expect(WINDOWS_APP_CACHE_CONTROL).toBe("public, max-age=60, s-maxage=60");
    expect(response.headers.get("Cache-Control")).toBe(
      WINDOWS_APP_CACHE_CONTROL,
    );
  });

  it.each([
    ["GitHub answers the file itself", answer(200)],
    ["GitHub has no newest release", answer(404)],
    ["GitHub is failing", answer(503)],
    ["the redirect names no address", answer(302)],
    // Each names a release's own file, in an answer that is not GitHub's 302.
    [
      "GitHub answers the file and names an address",
      answer(200, OF_THE_RELEASE),
    ],
    ["the redirect is a permanent one", answer(301, OF_THE_RELEASE)],
    ["the redirect is a 307", answer(307, OF_THE_RELEASE)],
  ])("says unknown when %s", async (_case, reply) => {
    const fetchSpy = serve({ [NEWEST]: reply });

    expect(await (await GET()).json()).toEqual({ state: "unknown" });
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it.each([
    [
      "another host",
      `https://github.com.example.com/Significant-Gravitas/AutoGPT/releases/download/v1/${FILE}`,
    ],
    ["plain HTTP", OF_THE_RELEASE.replace("https://", "http://")],
    [
      "another repository",
      `https://github.com/someone-else/AutoGPT/releases/download/v1/${FILE}`,
    ],
    ["another file", `${RELEASES}/download/v1/setup.exe`],
    ["a longer file name", `${OF_THE_RELEASE}.html`],
    ["a path with ..", `${RELEASES}/download/../../../evil/${FILE}`],
    ["a path with .. for a tag", `${RELEASES}/download/../${FILE}`],
    ["a tag with a folder in it", `${RELEASES}/download/v1/extra/${FILE}`],
    ["a query", `${OF_THE_RELEASE}?to=https://example.com`],
    ["an address on this host", `/releases/download/v1/${FILE}`],
    [
      "an address that only ends as a release's own file does",
      `https://example.com/?to=${OF_THE_RELEASE}`,
    ],
  ])("follows no redirect to %s, and says unknown", async (_case, location) => {
    const fetchSpy = serve({ [NEWEST]: answer(302, location) });

    expect(await (await GET()).json()).toEqual({ state: "unknown" });
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["a server error", answer(503)],
    ["a refusal", answer(403)],
    ["too many requests", answer(429)],
  ])(
    "says unknown, not that the app is missing, when the second look gets %s",
    async (_case, reply) => {
      serve({
        [NEWEST]: answer(302, OF_THE_RELEASE),
        [OF_THE_RELEASE]: reply,
      });

      expect(await (await GET()).json()).toEqual({ state: "unknown" });
    },
  );

  it.each<[string, Answers]>([
    ["the first look", { [NEWEST]: new Error("network") }],
    [
      "the second look",
      {
        [NEWEST]: answer(302, OF_THE_RELEASE),
        [OF_THE_RELEASE]: new Error("network"),
      },
    ],
  ])("says unknown when %s can't reach GitHub", async (_case, addresses) => {
    serve(addresses);

    const response = await GET();

    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ state: "unknown" });
  });

  describe("when GitHub stalls", () => {
    beforeEach(() => {
      vi.useFakeTimers();
      // AbortSignal.timeout runs on Node's own clock; drive it from the fake one.
      vi.spyOn(AbortSignal, "timeout").mockImplementation((ms) => {
        const controller = new AbortController();
        setTimeout(
          () => controller.abort(new DOMException("timed out", "TimeoutError")),
          ms,
        );
        return controller.signal;
      });
    });

    afterEach(() => {
      vi.useRealTimers();
    });

    it.each<[string, Answers]>([
      ["the first look", { [NEWEST]: STALL }],
      [
        "the second look",
        { [NEWEST]: answer(302, OF_THE_RELEASE), [OF_THE_RELEASE]: STALL },
      ],
    ])("gives up on %s and says unknown", async (_case, addresses) => {
      serve(addresses);

      const pending = GET();
      await vi.advanceTimersByTimeAsync(WINDOWS_APP_LOOK_TIMEOUT_MS);

      expect(await (await pending).json()).toEqual({ state: "unknown" });
    });
  });
});
