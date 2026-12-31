import { describe, expect, it } from "vitest";

import { pauseBody } from "../../helpers";
import { pauseAfterRefusal, primaryAction } from "./helpers";

describe("pauseAfterRefusal", () => {
  it("clears the expert identity when an account limit replaces the pause", () => {
    const next = pauseAfterRefusal(
      {
        reason: "daily",
        resets_at: "2026-12-23T00:00:00.000Z",
        steps: null,
        checkpoint_saved: false,
        started: false,
        expert_id: "expert-1",
      },
      "daily",
      "2026-12-23T01:00:00.000Z",
    );

    expect(next.expert_id).toBeNull();
    expect(next.reason).toBe("daily");
    expect(next.resets_at).toBe("2026-12-23T01:00:00.000Z");
  });
});

describe("primaryAction", () => {
  const expertPause = {
    reason: "daily" as const,
    resets_at: "2026-12-23T01:00:00.000Z",
    steps: null,
    checkpoint_saved: false,
    started: false,
    expert_id: "expert-1",
  };

  it("offers no resume for an expert's own limit", () => {
    const resume = { resumesAt: null };
    expect(
      primaryAction({ pause: expertPause, budgetBack: false, resume }),
    ).toBeNull();
    expect(
      primaryAction({ pause: expertPause, budgetBack: true, resume }),
    ).toBe("keep_going");
  });

  it("still offers resume for an account allowance", () => {
    const pause = { ...expertPause, expert_id: null };
    expect(
      primaryAction({ pause, budgetBack: false, resume: { resumesAt: null } }),
    ).toBe("resume");
  });
});

describe("an expert limit that has reset since", () => {
  it.each([
    ["daily" as const, "this expert's credit limit was used up"],
    ["weekly" as const, "this expert's weekly budget was used up"],
  ])("is described in the past tense (%s)", (reason, was) => {
    const body = pauseBody({
      pause: {
        reason,
        resets_at: "2026-12-23T01:00:00.000Z",
        steps: null,
        checkpoint_saved: false,
        started: false,
        expert_id: "expert-1",
      },
      name: "Maria",
      budgetBack: true,
    });

    expect(body).toBe(
      `Maria didn't start this because ${was}. It has reset since.`,
    );
  });
});
