import type { ErrorEvent } from "@sentry/nextjs";
import posthog from "posthog-js";
import {
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";
import {
  answerCookiebot,
  configureCookiebot,
  installCookiebot,
  removeCookiebot,
} from "@/tests/integrations/cookiebot";
import { createPostHogSentryProcessor } from "../sentry-posthog";

const dsn =
  "https://key@o4505260022104064.ingest.us.sentry.io/4507946746380288";
const processEvent = createPostHogSentryProcessor(dsn);

function sentryEvent(level: ErrorEvent["level"] = "error"): ErrorEvent {
  return {
    type: undefined,
    event_id: "0123456789abcdef0123456789abcdef",
    level,
    exception: {
      values: [
        {
          type: "TypeError",
          value: "Could not load workflow",
          stacktrace: {
            frames: [
              { filename: "https://app.example.com/app.js", lineno: 42 },
            ],
          },
        },
      ],
    },
    tags: { environment: "test" },
  };
}

// What posthog-js keeps about the recording it has sent so far.
function setSentRecording(sessionId: string, size: number) {
  posthog.persistence?.register({ $sess_rec_flush_size: { sessionId, size } });
}

beforeAll(() => {
  posthog.init("phc_test", {
    api_host: "https://posthog.example.com",
    ui_host: "https://eu.posthog.com",
    persistence: "memory",
    capture_pageview: false,
    capture_pageleave: false,
    autocapture: false,
    capture_exceptions: false,
    disable_session_recording: true,
    advanced_disable_flags: true,
    disable_external_dependency_loading: true,
    opt_out_capturing_by_default: true,
  });
});

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
  vi.stubEnv("NEXT_PUBLIC_POSTHOG_KEY", "phc_test");
  vi.stubEnv("NEXT_PUBLIC_POSTHOG_HOST", "https://eu.i.posthog.com");
  configureCookiebot();
  installCookiebot({ statistics: true });
  vi.spyOn(posthog, "capture").mockReturnValue(undefined);
  posthog.opt_in_capturing({ captureEventName: false });
  posthog.identify("user-123");
  vi.mocked(posthog.capture).mockClear();
});

afterEach(() => {
  posthog.opt_out_capturing();
  removeCookiebot();
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});

describe("Sentry to PostHog correlation", () => {
  it.each(["error", "fatal"] as const)(
    "mirrors one %s with exact event, person and replay links",
    (level) => {
      vi.spyOn(posthog, "sessionRecordingStarted").mockReturnValue(true);
      setSentRecording(posthog.get_session_id(), 1024);
      vi.spyOn(posthog, "get_session_replay_url").mockReturnValue(
        "https://eu.posthog.com/replay/session?t=42",
      );
      const event = sentryEvent(level);

      expect(processEvent(event)).toBe(event);

      expect(posthog.capture).toHaveBeenCalledOnce();
      expect(posthog.capture).toHaveBeenCalledWith(
        "$exception",
        expect.objectContaining({
          $sentry_event_id: event.event_id,
          $sentry_url: `https://sentry.io/organizations/significant-gravitas/issues/?project=4507946746380288&query=${event.event_id}`,
          $exception_message: "Could not load workflow",
          $exception_level: level,
          $exception_list: [
            expect.objectContaining({
              stacktrace: expect.objectContaining({
                frames: [expect.objectContaining({ lineno: 42 })],
              }),
            }),
          ],
        }),
        expect.anything(),
      );
      expect(event.tags).toEqual({
        environment: "test",
        "PostHog Person URL":
          "https://eu.posthog.com/project/phc_test/person/user-123",
        "PostHog Recording URL": "https://eu.posthog.com/replay/session?t=42",
      });
      expect(posthog.get_session_replay_url).toHaveBeenCalledWith({
        withTimestamp: true,
      });
    },
  );

  it.each([
    ["nothing of it was sent yet", () => posthog.get_session_id(), 0],
    ["what was sent is another session's", () => "another-session", 1024],
  ])(
    "leaves out the replay link while recording if %s",
    (_, sessionID, size) => {
      vi.spyOn(posthog, "sessionRecordingStarted").mockReturnValue(true);
      setSentRecording(sessionID(), size);
      const event = sentryEvent();

      processEvent(event);

      expect(event.tags).toHaveProperty("PostHog Person URL");
      expect(event.tags).not.toHaveProperty("PostHog Recording URL");
    },
  );

  it("links anonymous visitors without inventing a recording", () => {
    posthog.reset();
    posthog.opt_in_capturing({ captureEventName: false });
    vi.mocked(posthog.capture).mockClear();
    const event = sentryEvent();
    processEvent(event);
    expect(event.tags?.["PostHog Person URL"]).toContain(
      `/person/${posthog.get_distinct_id()}`,
    );
    expect(event.tags).not.toHaveProperty("PostHog Recording URL");
    expect(posthog.capture).toHaveBeenCalledOnce();
  });

  it.each(["warning", "info", "debug", "log"] as const)(
    "does not mirror %s events",
    (level) => {
      const event = sentryEvent(level);
      expect(processEvent(event)).toBe(event);
      expect(event.tags).toEqual({ environment: "test" });
      expect(posthog.capture).not.toHaveBeenCalled();
    },
  );

  it("mirrors an error-level message as an exception PostHog can group", () => {
    const event: ErrorEvent = {
      type: undefined,
      event_id: "0123456789abcdef0123456789abcdef",
      level: "error",
      message: "Request failed on client: GET /api/chat/sessions 502",
    };
    expect(processEvent(event)).toBe(event);
    expect(event.exception).toBeUndefined();
    expect(event.tags).toHaveProperty("PostHog Person URL");
    expect(posthog.capture).toHaveBeenCalledWith(
      "$exception",
      expect.objectContaining({
        $exception_message:
          "Request failed on client: GET /api/chat/sessions 502",
        $exception_list: [
          expect.objectContaining({
            type: "Error",
            value: "Request failed on client: GET /api/chat/sessions 502",
          }),
        ],
      }),
      expect.anything(),
    );
  });

  it("mirrors a message without its URL query or IDs, so one message stays one issue", () => {
    processEvent({
      type: undefined,
      event_id: "0123456789abcdef0123456789abcdef",
      level: "error",
      message:
        "Failed to fetch https://files.example.com/out.png?X-Goog-Signature=abc&e=1: 403 (block 9c1f6a52-3c0e-4b7e-9d0a-6f1e2b3c4d5e)",
    });
    expect(posthog.capture).toHaveBeenCalledWith(
      "$exception",
      expect.objectContaining({
        $exception_list: [
          expect.objectContaining({
            value:
              "Failed to fetch https://files.example.com/out.png: 403 (block {id})",
          }),
        ],
      }),
      expect.anything(),
    );
  });

  it.each([
    [
      "WebSocket closed: wss://api.example.com/ws?redirect=https://example.com&token=secret",
      "WebSocket closed: wss://api.example.com/ws",
    ],
    [
      "Failed to fetch https://files.example.com/a.png?t=1:2, retrying.",
      "Failed to fetch https://files.example.com/a.png, retrying.",
    ],
    [
      "Redirect failed (https://app.example.com/login?return_to=/foo)bar&token=secret) retrying",
      "Redirect failed (https://app.example.com/login) retrying",
    ],
    [
      "Failed to fetch https://example.com/?label='quoted'&token=secret retrying",
      "Failed to fetch https://example.com/ retrying",
    ],
    [
      "?token=secret&label='quoted'",
      "Error message with no text but a URL query",
    ],
  ])("removes the whole query, colons included: %s", (message, value) => {
    processEvent({
      type: undefined,
      event_id: "0123456789abcdef0123456789abcdef",
      level: "error",
      message,
    });
    expect(posthog.capture).toHaveBeenCalledWith(
      "$exception",
      expect.objectContaining({
        $exception_message: value,
        $exception_list: [expect.objectContaining({ value })],
      }),
      expect.anything(),
    );
  });

  it.each(["fetch", "xhr"])(
    "does not mirror a failed %s response the HttpClient integration reports",
    (type) => {
      const event = sentryEvent();
      event.exception!.values![0].mechanism = {
        type: `auto.http.client.${type}`,
        handled: false,
      };
      expect(processEvent(event)).toBe(event);
      expect(event.tags).toEqual({ environment: "test" });
      expect(posthog.capture).not.toHaveBeenCalled();
    },
  );

  it.each([undefined, { statistics: false }, { marketing: true }])(
    "requires analytics consent: %j",
    (answer) => {
      installCookiebot(answer);
      const event = sentryEvent();
      expect(processEvent(event)).toBe(event);
      expect(event.tags).toEqual({ environment: "test" });
      expect(posthog.capture).not.toHaveBeenCalled();
    },
  );

  it("stops immediately on consent withdrawal", () => {
    processEvent(sentryEvent());
    answerCookiebot({ statistics: false });
    const event = sentryEvent();
    processEvent(event);
    expect(posthog.capture).toHaveBeenCalledOnce();
    expect(event.tags).toEqual({ environment: "test" });
  });

  it("respects SDK opt-out even with banner consent", () => {
    posthog.opt_out_capturing();
    const event = sentryEvent();
    processEvent(event);
    expect(event.tags).toEqual({ environment: "test" });
    expect(posthog.capture).not.toHaveBeenCalled();
  });

  it("does not mirror when PostHog is disabled", () => {
    vi.stubEnv("NEXT_PUBLIC_POSTHOG_KEY", "");
    const event = sentryEvent();
    processEvent(event);
    expect(event.tags).toEqual({ environment: "test" });
    expect(posthog.capture).not.toHaveBeenCalled();
  });

  it.each([
    "https://key@o4505260022104064.ingest.us.sentry.io/123",
    "https://key@o4505260022104064.ingest.sentry.io/123",
  ])("uses the configured preview project from %s", (previewDSN) => {
    createPostHogSentryProcessor(previewDSN)(sentryEvent());
    expect(posthog.capture).toHaveBeenCalledWith(
      "$exception",
      expect.objectContaining({
        $sentry_url: expect.stringContaining("project=123&query="),
      }),
      expect.anything(),
    );
  });

  it.each([
    undefined,
    "invalid",
    "https://key@o123.ingest.sentry.io/7",
    "https://key@sentry.example.com/7",
  ])("does not invent an AutoGPT Sentry link for %s", (otherDSN) => {
    createPostHogSentryProcessor(otherDSN)(sentryEvent());
    expect(posthog.capture).toHaveBeenCalledOnce();
    expect(vi.mocked(posthog.capture).mock.calls[0][1]).not.toHaveProperty(
      "$sentry_url",
    );
  });

  it("keeps Sentry reporting when PostHog fails", () => {
    vi.mocked(posthog.capture).mockImplementation(() => {
      throw new Error("PostHog unavailable");
    });
    const event = sentryEvent();
    expect(processEvent(event)).toBe(event);
    expect(posthog.capture).toHaveBeenCalledOnce();
  });
});

describe("stack frames PostHog can resolve to source", () => {
  const origin = window.location.origin;
  const pageScript = `${origin}/_next/static/chunks/app/(platform)/library/agents/%5Bid%5D/page-4f2a.js?dpl=dpl_1`;
  const sharedScript = `${origin}/_next/static/chunks/18993-6c50.js?dpl=dpl_1`;
  const mainScript = `${origin}/_next/static/chunks/main-app-1.js?dpl=dpl_1`;

  type ChunkIDs = { _posthogChunkIds?: Record<string, string> };

  // posthog-js and Sentry both run before the chunk IDs of later scripts
  // appear, so each test sets them as a loaded page would have.
  function loadScripts(chunkIDs: Record<string, string> | undefined) {
    (globalThis as ChunkIDs)._posthogChunkIds = chunkIDs;
  }

  afterEach(() => {
    delete (globalThis as ChunkIDs)._posthogChunkIds;
  });

  function eventWithFrames(filenames: string[]): ErrorEvent {
    return {
      type: undefined,
      event_id: "0123456789abcdef0123456789abcdef",
      level: "error",
      exception: {
        values: [
          {
            type: "TypeError",
            value: "Cannot read properties of undefined",
            stacktrace: {
              frames: filenames.map((filename, index) => ({
                filename,
                function: `f${index}`,
                lineno: 1,
                colno: 100 + index,
                in_app: true,
              })),
            },
          },
        ],
      },
    };
  }

  function mirroredFrames() {
    const [[, properties]] = vi.mocked(posthog.capture).mock.calls;
    return (
      properties as {
        $exception_list: {
          stacktrace: { frames: Record<string, unknown>[] };
        }[];
      }
    ).$exception_list[0].stacktrace.frames;
  }

  it("gives each frame its script's real URL and chunk ID, whichever browser recorded it", () => {
    loadScripts({
      // Each browser formats the stack a script records its own way.
      [`Error\n    at Module.<anonymous> (${pageScript}:1:31)\n    at ${origin}/_next/static/chunks/webpack-1.js:1:900`]:
        "chunk-page",
      [`@${sharedScript}:1:31\n@${origin}/_next/static/chunks/webpack-1.js:1:900`]:
        "chunk-shared",
      [`global code@${mainScript}:1:31`]: "chunk-main",
    });
    const event = eventWithFrames([
      "app:///_next/static/chunks/main-app-1.js?dpl=dpl_1",
      "app:///_next/static/chunks/18993-6c50.js?dpl=dpl_1",
      "app:///_next/static/chunks/app/(platform)/library/agents/[id]/page-4f2a.js?dpl=dpl_1",
    ]);
    const sentryFrames = structuredClone(
      event.exception!.values![0].stacktrace,
    );

    expect(processEvent(event)).toBe(event);

    expect(mirroredFrames()).toEqual([
      expect.objectContaining({
        filename: mainScript,
        chunk_id: "chunk-main",
        function: "f0",
        lineno: 1,
        colno: 100,
        in_app: true,
      }),
      expect.objectContaining({
        filename: sharedScript,
        chunk_id: "chunk-shared",
        colno: 101,
      }),
      expect.objectContaining({
        filename: pageScript,
        chunk_id: "chunk-page",
        colno: 102,
      }),
    ]);
    expect(event.exception!.values![0].stacktrace).toEqual(sentryFrames);
    expect(event.tags).toHaveProperty("PostHog Person URL");
  });

  it("finds the chunk ID of a frame Sentry left as a URL", () => {
    loadScripts({ [`Error\n    at ${sharedScript}:1:31`]: "chunk-shared" });

    processEvent(eventWithFrames([sharedScript]));

    expect(mirroredFrames()).toEqual([
      expect.objectContaining({
        filename: sharedScript,
        chunk_id: "chunk-shared",
      }),
    ]);
  });

  it.each([
    ["no script recorded a chunk ID", undefined],
    [
      "only other scripts recorded one",
      { [`Error\n    at ${sharedScript}:1:31`]: "chunk-shared" },
    ],
  ])(
    "still gives our script its URL when %s, so PostHog can fetch its public map",
    (_, chunkIDs) => {
      loadScripts(chunkIDs);

      processEvent(
        eventWithFrames([
          "app:///_next/static/chunks/app/(platform)/library/agents/[id]/page-4f2a.js?dpl=dpl_1",
        ]),
      );

      const [frame] = mirroredFrames();
      expect(frame.filename).toBe(
        `${origin}/_next/static/chunks/app/(platform)/library/agents/[id]/page-4f2a.js?dpl=dpl_1`,
      );
      expect(frame).not.toHaveProperty("chunk_id");
    },
  );

  it("leaves frames that are not our scripts as Sentry has them", () => {
    loadScripts({ [`Error\n    at ${sharedScript}:1:31`]: "chunk-shared" });
    const filenames = [
      "app:///uc.js",
      "https://consent.cookiebot.com/uc.js",
      "<anonymous>",
    ];

    processEvent(eventWithFrames(filenames));

    expect(mirroredFrames().map((frame) => frame.filename)).toEqual(filenames);
    for (const frame of mirroredFrames()) {
      expect(frame).not.toHaveProperty("chunk_id");
    }
  });
});
