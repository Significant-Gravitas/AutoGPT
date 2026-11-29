import { REDACTED } from "@/lib/sentry-url-redaction";
import type { CapturedNetworkRequest, CaptureResult } from "posthog-js";
import { describe, expect, it } from "vitest";
import { maskRecordedRequest, scrubURLSecrets } from "../posthog-url-secrets";

const TOKEN = "r3s3t-t0k3n";
const RESET_LINK = `https://platform.agpt.co/reset-password?token=${TOKEN}`;
const MASKED_RESET_LINK = `https://platform.agpt.co/reset-password?token=${REDACTED}`;

function event(overrides: Partial<CaptureResult>): CaptureResult {
  return {
    uuid: "019a-event",
    event: "$pageview",
    properties: {},
    timestamp: new Date("2026-11-29T12:00:00Z"),
    ...overrides,
  };
}

describe("scrubURLSecrets", () => {
  it("masks a reset link's token in a page view, its person properties included", () => {
    const pageView = event({
      properties: {
        token: "phc_project_key",
        distinct_id: "019a-visitor",
        $current_url: RESET_LINK,
        $host: "platform.agpt.co",
        $pathname: "/reset-password",
        $referrer: "$direct",
        $session_entry_url: RESET_LINK,
        $session_entry_pathname: "/reset-password",
        $lib: "web",
        source: "web",
      },
      $set_once: {
        $initial_current_url: RESET_LINK,
        $initial_pathname: "/reset-password",
        $initial_referrer: "$direct",
      },
    });

    const scrubbed = scrubURLSecrets(pageView);

    expect(scrubbed?.properties).toEqual({
      ...pageView.properties,
      $current_url: MASKED_RESET_LINK,
      $session_entry_url: MASKED_RESET_LINK,
    });
    expect(scrubbed?.$set_once).toEqual({
      ...pageView.$set_once,
      $initial_current_url: MASKED_RESET_LINK,
    });
    expect(scrubbed?.uuid).toBe(pageView.uuid);
    expect(scrubbed?.timestamp).toBe(pageView.timestamp);
  });

  it("masks what a form put in the URL, on the page it went to and the one after", () => {
    const submitted =
      "https://platform.agpt.co/reset-password?password=typed-1&confirmPassword=typed-1";
    const pageLeave = event({
      event: "$pageleave",
      properties: {
        $current_url: "https://platform.agpt.co/login",
        $referrer: submitted,
        $prev_pageview_pathname: "/reset-password",
      },
    });

    expect(scrubURLSecrets(pageLeave)?.properties.$referrer).toBe(
      `https://platform.agpt.co/reset-password?password=${REDACTED}&confirmPassword=${REDACTED}`,
    );
  });

  it("masks the links on a clicked element, in both forms autocapture records them", () => {
    const click = event({
      event: "$autocapture",
      properties: {
        $event_type: "click",
        $current_url: "https://platform.agpt.co/settings/bots",
        $elements: [
          {
            tag_name: "a",
            $el_text: "Finish setup",
            attr__href: "/link/l1nk-t0k3n?platform=discord",
            nth_child: 1,
          },
        ],
        $elements_chain:
          'a:text="Finish setup"attr__href="/link/l1nk-t0k3n?platform=discord&amp;code=c0de"nth-child="1"',
      },
    });

    const properties = scrubURLSecrets(click)?.properties;

    expect(properties?.$elements[0].attr__href).toBe(
      `/link/${REDACTED}?platform=discord`,
    );
    expect(properties?.$elements[0].$el_text).toBe("Finish setup");
    expect(properties?.$elements_chain).toBe(
      `a:text="Finish setup"attr__href="/link/${REDACTED}?platform=discord&amp;code=${REDACTED}"nth-child="1"`,
    );
  });

  it("keeps person properties and values that aren't URLs", () => {
    const identify = event({
      event: "$identify",
      properties: { $current_url: "https://platform.agpt.co/home" },
      $set: { email: "someone@example.com", name: "Some One" },
    });

    expect(scrubURLSecrets(identify)).toEqual(identify);
  });

  it("passes a replay's recording on as it is, but masks the event's own URLs", () => {
    const snapshotData = [{ type: 4, data: { href: MASKED_RESET_LINK } }];
    const snapshot = event({
      event: "$snapshot",
      properties: {
        $snapshot_data: snapshotData,
        $current_url: RESET_LINK,
      },
    });

    const scrubbed = scrubURLSecrets(snapshot);

    expect(scrubbed?.properties.$snapshot_data).toBe(snapshotData);
    expect(scrubbed?.properties.$current_url).toBe(MASKED_RESET_LINK);
  });

  it("passes on an event an earlier hook dropped", () => {
    expect(scrubURLSecrets(null)).toBeNull();
  });
});

describe("maskRecordedRequest", () => {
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

  it("masks the page's own URL, as the recording's navigation entry", () => {
    expect(
      maskRecordedRequest(
        request({ name: RESET_LINK, entryType: "navigation" }),
      ).name,
    ).toBe(MASKED_RESET_LINK);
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
});
