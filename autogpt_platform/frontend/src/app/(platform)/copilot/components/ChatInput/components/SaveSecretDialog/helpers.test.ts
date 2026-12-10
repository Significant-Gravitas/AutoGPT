import { describe, expect, it } from "vitest";
import { defaultConnectionName, maskSecret, replaceSecret } from "./helpers";

// Assembled at run time so no secret scanner mistakes it for a leaked key.
const KEY = "sk-" + "proj-" + "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bC1eF3hJ5";

describe("SaveSecretDialog helpers", () => {
  it("names the connection after the service and the day", () => {
    expect(
      defaultConnectionName(
        { provider: "openai", service: "OpenAI", noun: "key", value: KEY },
        new Date(2026, 11, 10),
      ),
    ).toBe("OpenAI key (from chat, 10 Dec)");
  });

  it("shows only the ends of the key", () => {
    const masked = maskSecret(KEY);
    expect(masked).toBe(`sk-proj-…${KEY.slice(-4)}`);
    expect(masked).not.toContain(KEY.slice(8, -4));
  });

  it("replaces every copy of the key and puts the caret after the first", () => {
    expect(replaceSecret(`a ${KEY} b ${KEY}`, KEY, "[x]")).toEqual({
      value: "a [x] b [x]",
      caret: "a [x]".length,
    });
  });

  it("leaves text without the key alone", () => {
    expect(replaceSecret("no key here", KEY, "[x]")).toBeNull();
  });
});
