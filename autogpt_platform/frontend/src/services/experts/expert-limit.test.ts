import { describe, expect, it } from "vitest";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { getExpertLimitCode, readActiveLimit } from "./expert-limit";

function refusal(detail: unknown) {
  return new ApiError("Refused", 409, { detail });
}

describe("getExpertLimitCode", () => {
  it("reads the code, and nothing out of any other answer", () => {
    expect(
      getExpertLimitCode({
        detail: { code: "raised_expert_lifetime_limit", limit: 100 },
      }),
    ).toBe("raised_expert_lifetime_limit");
    expect(getExpertLimitCode({ detail: "legacy error" })).toBeNull();
    expect(getExpertLimitCode(null)).toBeNull();
  });
});

describe("readActiveLimit", () => {
  it.each([
    [refusal({ code: "active_expert_limit", limit: 35 }), { limit: 35 }],
    [refusal({ code: "active_expert_limit" }), { limit: null }],
    [refusal({ code: "raised_expert_lifetime_limit", limit: 100 }), null],
    [refusal("No"), null],
    [new Error("Down"), null],
  ])("%#", (error, limit) => {
    expect(readActiveLimit(error)).toEqual(limit);
  });
});
