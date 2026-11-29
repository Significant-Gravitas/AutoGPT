import { REDACTED } from "@/lib/credential-paths";
import type { CapturedNetworkRequest } from "posthog-js";
import { record } from "posthog-js/rrweb";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  maskRecordedAttribute,
  maskRecordedRequest,
} from "../posthog-replay-masking";

const TOKEN = "r3s3t-t0k3n";
const RESET_LINK = `https://platform.agpt.co/reset-password?token=${TOKEN}`;
const MASKED_RESET_LINK = `https://platform.agpt.co/reset-password?token=${REDACTED}`;
// posthog-js cuts every string property to this length.
const LONGEST_PROPERTY = 65_535;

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

  it("keeps every other part of the request", () => {
    const plain = request({
      requestBody: JSON.stringify({ name: "My workflow" }),
      responseBody: JSON.stringify({ id: "a-1", runs: 3 }),
    });

    expect(maskRecordedRequest(plain)).toEqual(plain);
  });

  it("checks a long body in well under 50 ms", () => {
    const long = request({
      method: "POST",
      requestBody: "12345678--".repeat(LONGEST_PROPERTY / 10),
    });

    expect(fastestOfThree(() => maskRecordedRequest(long))).toBeLessThan(50);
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
  ])("masks the secret a link's %s carries", (name, value, expected) => {
    expect(maskRecordedAttribute(name, value)).toBe(expected);
  });

  it.each([
    ["class", "flex items-center data-[state=open]:bg-surface"],
    ["href", "https://platform.agpt.co/library?sort=updated"],
    ["aria-label", "Use code=ABC at checkout"],
  ])("keeps a %s that holds nothing secret", (name, value) => {
    expect(maskRecordedAttribute(name, value)).toBe(value);
  });

  it("checks a long attribute in well under 50 ms", () => {
    const long = `https://platform.agpt.co/x?q=${"a@".repeat(LONGEST_PROPERTY / 2)}`;

    expect(
      fastestOfThree(() => maskRecordedAttribute("href", long)),
    ).toBeLessThan(50);
  });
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

// The fastest of three runs, so a garbage collection mid-run can't fail it.
function fastestOfThree(run: () => void) {
  let fastest = Infinity;
  for (let attempt = 0; attempt < 3; attempt++) {
    const started = performance.now();
    run();
    fastest = Math.min(fastest, performance.now() - started);
  }
  return fastest;
}
