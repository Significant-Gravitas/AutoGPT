import { REDACTED } from "@/lib/credential-paths";
import {
  CRAFTED_INPUT_LIMIT_MS,
  CRAFTED_INPUT_TEST_TIMEOUT_MS,
  fastestTryMs,
} from "@/tests/integrations/crafted-input-time";
import type { CaptureResult, PostHog } from "posthog-js";
import { describe, expect, it, vi } from "vitest";
import {
  maskStoredLanding,
  maskStoredLandingBeforeFlags,
  maskStoredLandingOnCapture,
  scrubURLSecrets,
} from "../posthog-url-secrets";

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

  it("joins the clicks of two shares of one page under their masked key", () => {
    const heatmap = event({
      event: "$$heatmap",
      properties: {
        $heatmap_data: {
          "https://platform.agpt.co/share/chat/sh4re-0ne": [
            { x: 1, y: 2, target_fixed: false, type: "click" },
          ],
          "https://platform.agpt.co/share/chat/sh4re-tw0": [
            { x: 3, y: 4, target_fixed: false, type: "click" },
          ],
          "https://platform.agpt.co/home": [
            { x: 5, y: 6, target_fixed: false, type: "rageclick" },
          ],
        },
      },
    });

    const data = scrubURLSecrets(heatmap)?.properties.$heatmap_data;

    expect(Object.keys(data)).toEqual([
      `https://platform.agpt.co/share/chat/${REDACTED}`,
      "https://platform.agpt.co/home",
    ]);
    expect(data[`https://platform.agpt.co/share/chat/${REDACTED}`]).toEqual([
      { x: 1, y: 2, target_fixed: false, type: "click" },
      { x: 3, y: 4, target_fixed: false, type: "click" },
    ]);
  });

  it("passes on an event an earlier hook dropped", () => {
    expect(scrubURLSecrets(null)).toBeNull();
  });
});

describe("scrubURLSecrets on a crafted event", () => {
  // posthog-js's longest property, a page's URL whose last value holds no
  // address, which a check that reads it from every position would take
  // seconds on.
  it(
    "masks one in under a second",
    () => {
      const rest = "a".repeat(65_535 - RESET_LINK.length - "&q=".length);
      const click = event({
        event: "$autocapture",
        properties: { $current_url: `${RESET_LINK}&q=${rest}`, $el_text: "Go" },
      });

      expect(fastestTryMs(() => scrubURLSecrets(click))).toBeLessThan(
        CRAFTED_INPUT_LIMIT_MS,
      );
      expect(scrubURLSecrets(click)?.properties.$current_url).toBe(
        `${MASKED_RESET_LINK}&q=${rest}`,
      );
    },
    CRAFTED_INPUT_TEST_TIMEOUT_MS,
  );
});

// The parts of posthog-js the landing is kept in.
function fakePostHog(landing?: unknown) {
  const props: Record<string, unknown> = { $initial_person_info: landing };
  const listeners = new Map<string, () => void>();
  const instance = {
    get_property: (name: string) => props[name],
    register: vi.fn((values: Record<string, unknown>) =>
      Object.assign(props, values),
    ),
    on: (name: string, listener: () => void) => {
      listeners.set(name, listener);
      return () => listeners.delete(name);
    },
  };
  return {
    posthog: instance as unknown as PostHog,
    register: instance.register,
    landing: () => props.$initial_person_info,
    store: (value: unknown) => {
      props.$initial_person_info = value;
    },
    emit: (name: string) => listeners.get(name)?.(),
  };
}

const STORED = { u: RESET_LINK, r: RESET_LINK, extra: 1 };
const MASKED_STORED = { u: MASKED_RESET_LINK, r: MASKED_RESET_LINK, extra: 1 };

describe("the landing posthog-js keeps for its flag requests", () => {
  it("is rewritten masked, and left alone when nothing in it was secret", () => {
    const visit = fakePostHog(STORED);

    maskStoredLanding(visit.posthog);
    maskStoredLanding(visit.posthog);

    expect(visit.landing()).toEqual(MASKED_STORED);
    expect(visit.register).toHaveBeenCalledOnce();
  });

  it("is masked as PostHog loads, before its first flag request, and again before each later one", () => {
    const visit = fakePostHog(STORED);

    maskStoredLandingBeforeFlags(visit.posthog);
    expect(visit.landing()).toEqual(MASKED_STORED);
    visit.store(STORED);
    visit.emit("featureFlagsReloading");

    expect(visit.landing()).toEqual(MASKED_STORED);
  });

  it("is masked as each event is captured, and the event passed on as it is", () => {
    const visit = fakePostHog(STORED);
    const step = maskStoredLandingOnCapture(visit.posthog);
    const pageView = event({ properties: { $current_url: RESET_LINK } });

    expect(step(pageView)).toBe(pageView);
    expect(visit.landing()).toEqual(MASKED_STORED);
    visit.store(STORED);
    step(pageView);
    expect(visit.landing()).toEqual(MASKED_STORED);
  });

  it("leaves a missing landing alone, and never throws", () => {
    const visit = fakePostHog(undefined);
    const broken = {
      get_property: () => {
        throw new Error("not loaded");
      },
    } as unknown as PostHog;

    maskStoredLanding(visit.posthog);

    expect(visit.register).not.toHaveBeenCalled();
    expect(() => maskStoredLanding(broken)).not.toThrow();
  });
});
