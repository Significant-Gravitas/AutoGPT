import { describe, expect, it } from "vitest";
import {
  defaultConnectionName,
  maskSecret,
  replaceSecret,
  whereSavedText,
} from "./helpers";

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

  it("leaves a longer key that starts with the saved one alone", () => {
    expect(replaceSecret(`${KEY} ${KEY}Z ${KEY}`, KEY, "[x]")).toEqual({
      value: `[x] ${KEY}Z [x]`,
      caret: "[x]".length,
    });
  });

  it("replaces a copy that other text runs straight into", () => {
    expect(replaceSecret(`${KEY}\\n${KEY} _${KEY}.`, KEY, "[x]")).toEqual({
      value: "[x]\\n[x] _[x].",
      caret: "[x]".length,
    });
  });

  it("leaves text without the key alone", () => {
    expect(replaceSecret("no key here", KEY, "[x]")).toBeNull();
  });

  it("says the connection is saved to the account, and shared with the expert in theirs", () => {
    expect(
      whereSavedText({ noun: "key", assistantName: "Otto", sharedWith: null }),
    ).toBe(
      "It's saved to your account, under Integrations, where you can see or delete it. In your message, the key is replaced with the connection's name, which Otto can use.",
    );
    expect(
      whereSavedText({
        noun: "token",
        assistantName: "Maria",
        sharedWith: "Maria",
      }),
    ).toBe(
      "It's saved to your account, under Integrations, where you can see or delete it, and shared with Maria. In your message, the token is replaced with the connection's name, which Maria can use.",
    );
  });
});
