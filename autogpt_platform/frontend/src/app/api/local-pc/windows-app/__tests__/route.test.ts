import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  WINDOWS_APP_CACHE_CONTROL,
  WINDOWS_APP_KEPT_FOR_MS,
  WINDOWS_APP_LOOK_TIMEOUT_MS,
} from "../helpers";

const RELEASES = "https://github.com/Significant-Gravitas/AutoGPT/releases";
const FILE = "AutoGPTLocalPC-win-x64-Setup.exe";
const NEWEST = `${RELEASES}/latest/download/${FILE}`;
const OF_THE_RELEASE = `${RELEASES}/download/autogpt-platform-beta-v0.12.3/${FILE}`;
const CHECKSUMS = `${RELEASES}/download/autogpt-platform-beta-v0.12.3/autogpt-shim-SHA256SUMS`;

// An upstream that never answers, only giving up when the request is aborted.
const STALL = Symbol("stall");

function answer(status: number, location?: string) {
  return new Response(null, {
    status,
    headers: location ? { location } : undefined,
  });
}

type Answers = Record<string, Response | Error | typeof STALL>;

const IN_STORAGE =
  "https://release-assets.githubusercontent.com/github-production-release-asset/1";
const HAS_THE_APP: Answers = {
  [NEWEST]: answer(302, OF_THE_RELEASE),
  [CHECKSUMS]: answer(302, IN_STORAGE),
  [OF_THE_RELEASE]: answer(302, IN_STORAGE),
};
// Before its downloads are all there, and after they are taken back.
const HAS_NO_CHECKSUMS: Answers = { ...HAS_THE_APP, [CHECKSUMS]: answer(404) };
const HAS_NO_APP_YET: Answers = {
  ...HAS_THE_APP,
  [OF_THE_RELEASE]: answer(404),
};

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

// The route keeps GitHub's answer for a minute, so each test asks a route
// that has kept nothing yet.
let GET: typeof import("../route").GET;

beforeEach(async () => {
  vi.resetModules();
  ({ GET } = await import("../route"));
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("GET /api/local-pc/windows-app", () => {
  it.each([
    ["redirects the file to its storage", answer(302, IN_STORAGE)],
    ["answers the file itself", answer(200)],
  ])(
    "gives the release's own address when GitHub %s",
    async (_case, theFile) => {
      serve({ ...HAS_THE_APP, [OF_THE_RELEASE]: theFile });

      const response = await GET();

      expect(response.status).toBe(200);
      expect(await response.json()).toEqual({
        state: "available",
        url: OF_THE_RELEASE,
      });
    },
  );

  it("is answered when a card asks, never when the frontend is built", async () => {
    expect((await import("../route")).dynamic).toBe("force-dynamic");
  });

  it.each([
    ["no Windows app", HAS_NO_APP_YET],
    ["the app and no list of checksums", HAS_NO_CHECKSUMS],
  ])("says not yet when the newest release has %s", async (_case, release) => {
    serve(release);

    expect(await (await GET()).json()).toEqual({ state: "not-yet" });
  });

  it("asks with HEAD and follows no redirect, so the file is never fetched", async () => {
    const fetchSpy = serve(HAS_THE_APP);

    await GET();

    expect(fetchSpy.mock.calls.map(([address]) => address)).toEqual([
      NEWEST,
      CHECKSUMS,
      OF_THE_RELEASE,
    ]);
    for (const [, init] of fetchSpy.mock.calls) {
      expect(init).toMatchObject({ method: "HEAD", redirect: "manual" });
    }
  });

  it("lets an answer be kept for a minute, by a browser and by a shared cache", async () => {
    serve(HAS_NO_APP_YET);

    const response = await GET();

    expect(WINDOWS_APP_CACHE_CONTROL).toBe("public, max-age=60, s-maxage=60");
    expect(response.headers.get("Cache-Control")).toBe(
      WINDOWS_APP_CACHE_CONTROL,
    );
  });

  it("lets nobody keep an answer that says GitHub could not be asked", async () => {
    serve({ [NEWEST]: answer(503) });

    const response = await GET();

    expect(await response.json()).toEqual({ state: "unknown" });
    expect(response.headers.get("Cache-Control")).toBe("no-store");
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

  describe.each([
    ["the list of checksums", CHECKSUMS],
    ["the app", OF_THE_RELEASE],
  ])("when GitHub is asked for %s", (_what, part) => {
    it.each([
      ["a server error", answer(503)],
      ["a refusal", answer(403)],
      ["too many requests", answer(429)],
    ])("says unknown, not that it is missing, to %s", async (_case, reply) => {
      serve({ ...HAS_THE_APP, [part]: reply });

      expect(await (await GET()).json()).toEqual({ state: "unknown" });
    });
  });

  it.each<[string, Answers]>([
    ["the first look", { [NEWEST]: new Error("network") }],
    ["the second look", { ...HAS_THE_APP, [CHECKSUMS]: new Error("network") }],
    [
      "the third look",
      { ...HAS_THE_APP, [OF_THE_RELEASE]: new Error("network") },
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
      ["the second look", { ...HAS_THE_APP, [CHECKSUMS]: STALL }],
      ["the third look", { ...HAS_THE_APP, [OF_THE_RELEASE]: STALL }],
    ])("gives up on %s and says unknown", async (_case, addresses) => {
      serve(addresses);

      const pending = GET();
      await vi.advanceTimersByTimeAsync(WINDOWS_APP_LOOK_TIMEOUT_MS);

      expect(await (await pending).json()).toEqual({ state: "unknown" });
    });
  });

  describe("the answer the deployment keeps", () => {
    beforeEach(() => {
      vi.useFakeTimers();
    });

    afterEach(() => {
      vi.useRealTimers();
    });

    it.each<[string, Answers, object]>([
      ["has the app", HAS_THE_APP, { state: "available", url: OF_THE_RELEASE }],
      ["has no app yet", HAS_NO_APP_YET, { state: "not-yet" }],
    ])(
      "asks GitHub once in a minute while the newest release %s, and again after it",
      async (_case, addresses, said) => {
        const fetchSpy = serve(addresses);

        expect(await (await GET()).json()).toEqual(said);
        expect(fetchSpy).toHaveBeenCalledTimes(3);

        vi.advanceTimersByTime(WINDOWS_APP_KEPT_FOR_MS - 1);
        expect(await (await GET()).json()).toEqual(said);
        expect(fetchSpy).toHaveBeenCalledTimes(3);

        vi.advanceTimersByTime(1);
        expect(await (await GET()).json()).toEqual(said);
        expect(fetchSpy.mock.calls.map(([address]) => address)).toEqual([
          NEWEST,
          CHECKSUMS,
          OF_THE_RELEASE,
          NEWEST,
          CHECKSUMS,
          OF_THE_RELEASE,
        ]);
      },
    );

    it("keeps an answer for a minute", () => {
      expect(WINDOWS_APP_KEPT_FOR_MS).toBe(60_000);
    });

    it("asks GitHub once for everyone who asks while it is being asked", async () => {
      let answerTheFirstLook = (_: Response) => {};
      const fetchSpy = vi
        .spyOn(global, "fetch")
        .mockImplementation(async (input) => {
          if (String(input) !== NEWEST) return answer(302, IN_STORAGE);
          return new Promise<Response>((resolve) => {
            answerTheFirstLook = resolve;
          });
        });

      const asked = [GET(), GET(), GET()];
      await vi.advanceTimersByTimeAsync(0);
      expect(fetchSpy).toHaveBeenCalledTimes(1);
      answerTheFirstLook(answer(302, OF_THE_RELEASE));

      for (const response of await Promise.all(asked)) {
        expect(await response.json()).toEqual({
          state: "available",
          url: OF_THE_RELEASE,
        });
      }
      expect(fetchSpy.mock.calls.map(([address]) => address)).toEqual([
        NEWEST,
        CHECKSUMS,
        OF_THE_RELEASE,
      ]);
    });

    it.each<[string, Answers]>([
      ["GitHub is failing", { [NEWEST]: answer(503) }],
      [
        "the last look is refused",
        { ...HAS_THE_APP, [OF_THE_RELEASE]: answer(429) },
      ],
      ["GitHub can't be reached", { [NEWEST]: new Error("network") }],
    ])(
      "keeps no answer when %s, and asks again the next time",
      async (_case, failing) => {
        serve(failing);
        expect(await (await GET()).json()).toEqual({ state: "unknown" });
        vi.restoreAllMocks();
        const fetchSpy = serve(HAS_THE_APP);

        expect(await (await GET()).json()).toEqual({
          state: "available",
          url: OF_THE_RELEASE,
        });
        expect(fetchSpy).toHaveBeenCalledTimes(3);
      },
    );

    it("asks again for the next card after a look that everyone waiting was told had failed", async () => {
      let failTheFirstLook = (_: Error) => {};
      vi.spyOn(global, "fetch").mockImplementation(
        () =>
          new Promise<Response>((_, reject) => {
            failTheFirstLook = reject;
          }),
      );
      const asked = [GET(), GET()];
      await vi.advanceTimersByTimeAsync(0);
      failTheFirstLook(new Error("network"));
      for (const response of await Promise.all(asked)) {
        expect(await response.json()).toEqual({ state: "unknown" });
      }
      vi.restoreAllMocks();
      const fetchSpy = serve(HAS_NO_APP_YET);

      expect(await (await GET()).json()).toEqual({ state: "not-yet" });
      expect(fetchSpy).toHaveBeenCalledTimes(3);
    });
  });
});
