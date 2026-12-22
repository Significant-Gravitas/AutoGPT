import { describe, expect, it } from "vitest";

import { pauseAfterRefusal } from "./helpers";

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
