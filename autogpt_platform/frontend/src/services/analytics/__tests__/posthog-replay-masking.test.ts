import { REDACTED } from "@/lib/credential-paths";
import {
  CRAFTED_INPUT_LIMIT_MS,
  CRAFTED_INPUT_TEST_TIMEOUT_MS,
  fastestTryMs,
} from "@/tests/integrations/crafted-input-time";
import { createRequire } from "node:module";
import type { CapturedNetworkRequest, PostHogConfig } from "posthog-js";
import { record } from "posthog-js/rrweb";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  maskRecordedAttribute,
  maskRecordedRequest,
} from "../posthog-replay-masking";

interface ReplayNetworkConfig {
  buildNetworkRequestOptions: (
    config: Partial<PostHogConfig>,
    remoteOptions: { recordBody: boolean; recordHeaders: boolean },
  ) => {
    recordBody: boolean;
    maskRequestFn: (
      request: CapturedNetworkRequest,
    ) => CapturedNetworkRequest | undefined;
  };
}

// The module posthog-js's recorder builds its network options with, loaded as
// posthog-js itself resolves it, so this is always the copy it records with.
const requireFromPostHog = createRequire(
  createRequire(import.meta.url).resolve("posthog-js"),
);
const { buildNetworkRequestOptions }: ReplayNetworkConfig = requireFromPostHog(
  "@posthog/browser-common/replay/network-config",
);

const TOKEN = "r3s3t-t0k3n";
const RESET_LINK = `https://platform.agpt.co/reset-password?token=${TOKEN}`;
const MASKED_RESET_LINK = `https://platform.agpt.co/reset-password?token=${REDACTED}`;
// posthog-js cuts every string property to this length.
const LONGEST_PROPERTY = 65_535;
const SHARE_LINK = "https://platform.agpt.co/share/chat/s-1";
const MASKED_SHARE_LINK = `https://platform.agpt.co/share/chat/${REDACTED}`;

function request(
  overrides: Partial<CapturedNetworkRequest>,
): CapturedNetworkRequest {
  return {
    name: "https://platform.agpt.co/api/proxy/api/library/agents",
    entryType: "resource",
    initiatorType: "fetch",
    method: "GET",
    status: 200,
    startTime: 10,
    duration: 5,
    ...overrides,
  } as CapturedNetworkRequest;
}

describe("maskRecordedRequest", () => {
  it("masks the page's own URL, as the recording's navigation entry", () => {
    expect(
      maskRecordedRequest(
        request({ name: RESET_LINK, entryType: "navigation" }),
      ).name,
    ).toBe(MASKED_RESET_LINK);
  });

  // As posthog-js passes the page's URL for a $pageview or $url_changed.
  it("masks the page's URL passed on its own", () => {
    const pageURL = { name: RESET_LINK } as CapturedNetworkRequest;

    expect(maskRecordedRequest(pageURL)).toEqual({ name: MASKED_RESET_LINK });
  });

  it("masks a redirect's target", () => {
    const masked = maskRecordedRequest(
      request({
        responseHeaders: { location: RESET_LINK, "content-type": "text/html" },
      }),
    );

    expect(masked.responseHeaders).toEqual({
      location: MASKED_RESET_LINK,
      "content-type": "text/html",
    });
  });

  it("leaves out a body that may hold a credential or a card number, as posthog-js does", () => {
    const masked = maskRecordedRequest(
      request({
        method: "POST",
        requestBody: JSON.stringify({ newPassword: "typed-1", token: TOKEN }),
        responseBody: JSON.stringify({ card: "4242 4242 4242 4242" }),
      }),
    );

    expect(masked.requestBody).toBe(REDACTED);
    expect(masked.responseBody).toBe(REDACTED);
  });

  it("leaves out a body that holds an email address, raw or encoded", () => {
    const masked = maskRecordedRequest(
      request({
        method: "POST",
        requestBody: JSON.stringify({ email: "someone@example.com" }),
        responseBody: "email=someone%40example.com&sent=1",
      }),
    );

    expect(masked.requestBody).toBe(REDACTED);
    expect(masked.responseBody).toBe(REDACTED);
  });

  it("leaves out a body that holds a plus address, raw or form-encoded", () => {
    const masked = maskRecordedRequest(
      request({
        method: "POST",
        requestBody: JSON.stringify({ to: "user+@example.com" }),
        responseBody: "to=ops%2B%40example.com",
      }),
    );

    expect(masked.requestBody).toBe(REDACTED);
    expect(masked.responseBody).toBe(REDACTED);
  });

  it("masks the secrets a body's URLs carry, and keeps the rest of it", () => {
    const masked = maskRecordedRequest(
      request({
        method: "POST",
        responseBody: JSON.stringify({ share_url: SHARE_LINK, shared: true }),
      }),
    );

    expect(masked.responseBody).toBe(
      JSON.stringify({ share_url: MASKED_SHARE_LINK, shared: true }),
    );
  });

  it("leaves out a body past 64 KB, whatever it holds", () => {
    const masked = maskRecordedRequest(
      request({
        responseBody: JSON.stringify({ rows: "a".repeat(64 * 1024) }),
      }),
    );

    expect(masked.responseBody).toBe(REDACTED);
  });

  it("keeps every other part of the request", () => {
    const plain = request({
      requestBody: JSON.stringify({ name: "My workflow" }),
      responseBody: JSON.stringify({ id: "a-1", runs: 3 }),
    });

    expect(maskRecordedRequest(plain)).toEqual(plain);
  });

  // A long body with no address in it, which a check that reads it from
  // every position would take seconds on.
  it(
    "checks a long body in under a second",
    () => {
      const long = request({
        method: "POST",
        requestBody: JSON.stringify({ note: "a".repeat(60_000) }),
      });

      expect(fastestTryMs(() => maskRecordedRequest(long))).toBeLessThan(
        CRAFTED_INPUT_LIMIT_MS,
      );
    },
    CRAFTED_INPUT_TEST_TIMEOUT_MS,
  );
});

// posthog-js's own network options: a project that turns body recording on
// gets each request's bodies through this mask, and no other way.
describe("posthog-js's network recording", () => {
  it("records a body only as the mask leaves it, once the project turns body recording on", () => {
    const options = buildNetworkRequestOptions(
      {
        api_host: "https://eu.i.posthog.com",
        session_recording: {
          maskCapturedNetworkRequestFn: maskRecordedRequest,
        },
      },
      { recordBody: true, recordHeaders: true },
    );

    const recorded = options.maskRequestFn(
      request({
        method: "POST",
        requestBody: JSON.stringify({ email: "someone@example.com" }),
        responseBody: JSON.stringify({ share_url: SHARE_LINK }),
      }),
    );

    expect(options.recordBody).toBe(true);
    expect(recorded?.requestBody).toBe(REDACTED);
    expect(recorded?.responseBody).toBe(
      JSON.stringify({ share_url: MASKED_SHARE_LINK }),
    );
  });
});

describe("maskRecordedAttribute", () => {
  it.each([
    [
      "href",
      "https://platform.agpt.co/link/l1nk-t0k3n",
      `https://platform.agpt.co/link/${REDACTED}`,
    ],
    ["href", RESET_LINK, MASKED_RESET_LINK],
    [
      "src",
      "https://storage.example.com/f.png?X-Amz-Signature=abc&X-Amz-Date=1",
      `https://storage.example.com/f.png?X-Amz-Signature=${REDACTED}&X-Amz-Date=1`,
    ],
    [
      "srcset",
      "https://s.example.com/a.png?sig=a 1x, https://s.example.com/b.png?sig=b 2x",
      `https://s.example.com/a.png?sig=${REDACTED} 1x, https://s.example.com/b.png?sig=${REDACTED} 2x`,
    ],
    ["content", SHARE_LINK, MASKED_SHARE_LINK],
    ["data-href", "/link/l1nk-t0k3n", `/link/${REDACTED}`],
  ])("masks the secret a link's %s carries", (name, value, expected) => {
    expect(maskRecordedAttribute(name, value)).toBe(expected);
  });

  it.each([
    ["href", "https://platform.agpt.co/library?sort=updated"],
    ["aria-label", "Use code=ABC at checkout"],
  ])("keeps a %s that holds nothing secret", (name, value) => {
    expect(maskRecordedAttribute(name, value)).toBe(value);
  });

  // What a replay needs as it was to draw the page, whatever it looks like.
  it.each([
    ["class", "hidden [&[data-token=x]]:block"],
    ["style", "background:url(https://s.example.com/a.png?sig=a)"],
    ["_cssText", ".a{background:url(https://s.example.com/a.png?sig=a)}"],
    ["src", "data:image/png;base64,aXRva2VuPWFi+/key=="],
  ])("keeps a %s as it is", (name, value) => {
    expect(maskRecordedAttribute(name, value)).toBe(value);
  });

  // posthog-js's longest property, a URL whose value holds no address, which
  // a check that reads it from every position would take seconds on.
  it(
    "checks a long attribute in under a second",
    () => {
      const long = `https://platform.agpt.co/x?q=${"a".repeat(LONGEST_PROPERTY - 30)}`;

      expect(
        fastestTryMs(() => maskRecordedAttribute("href", long)),
      ).toBeLessThan(CRAFTED_INPUT_LIMIT_MS);
    },
    CRAFTED_INPUT_TEST_TIMEOUT_MS,
  );
});

// The rrweb build posthog-js records with, so a recording is checked as it is
// made, not only the function it calls.
describe("a session replay's recording", () => {
  beforeEach(() => {
    // happy-dom names DOMTokenList without defining it; rrweb's start-up
    // polyfill reads its prototype.
    vi.stubGlobal("DOMTokenList", function DOMTokenList() {});
  });

  afterEach(() => {
    document.body.replaceChildren();
    vi.unstubAllGlobals();
  });

  it("masks the secrets in the page it snapshots, and in an attribute changed later", async () => {
    document.body.innerHTML =
      '<a href="/link/l1nk-t0k3n">Set up</a><img alt="" src="https://storage.example.com/f.png?X-Amz-Signature=abc">';
    const recorded: unknown[] = [];
    const stop = record({
      emit: (event) => recorded.push(event),
      maskAttributeFn: maskRecordedAttribute,
    });
    try {
      document.querySelector("a")?.setAttribute("href", "/share/s-1");
      await vi.waitFor(() =>
        expect(JSON.stringify(recorded)).toContain(`/share/${REDACTED}`),
      );

      const text = JSON.stringify(recorded);
      expect(text).toContain(`/link/${REDACTED}`);
      expect(text).toContain(`X-Amz-Signature=${REDACTED}`);
      expect(text).not.toContain("l1nk-t0k3n");
      expect(text).not.toContain("/share/s-1");
      expect(text).not.toContain("X-Amz-Signature=abc");
    } finally {
      stop?.();
    }
  });
});
