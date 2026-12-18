import { MAX_PROMPT_LENGTH, parsePromptLink } from "../helpers";

test("reads the expert and the message from the app's link", () => {
  expect(parsePromptLink("autogpt-app://prompt?expert=expert-1&text=Draft%20the%20report")).toEqual({
    expertID: "expert-1",
    text: "Draft the report",
    dictate: false,
  });
});

test("a link with no expert, or with otto, is for Otto", () => {
  expect(parsePromptLink("autogpt-app://prompt?text=Hi")?.expertID).toBeNull();
  expect(parsePromptLink("autogpt-app://prompt?expert=Otto&text=Hi")?.expertID).toBeNull();
  expect(parsePromptLink("autogpt-app://prompt?expert=%20&text=Hi")?.expertID).toBeNull();
});

test("takes the other ways a prompt link can be written", () => {
  for (const url of [
    "autogpt-app:///prompt?text=Hi",
    "autogpt-app://prompt/?text=Hi",
    "exp+autogpt-mobile://prompt?text=Hi",
    "/prompt?text=Hi",
    "prompt?text=Hi#ignored",
  ]) {
    expect(parsePromptLink(url)?.text).toBe("Hi");
  }
});

test("a link with nothing to say opens an empty composer", () => {
  expect(parsePromptLink("autogpt-app://prompt")).toEqual({
    expertID: null,
    text: "",
    dictate: false,
  });
  expect(parsePromptLink("autogpt-app://prompt?text=%20%0A%20")?.text).toBe("");
});

test("decodes a plus as a space and an encoded plus as a plus", () => {
  expect(parsePromptLink("autogpt-app://prompt?text=1+1%2B1")?.text).toBe("1 1+1");
});

test("keeps the first of a repeated value and ignores a broken one", () => {
  expect(parsePromptLink("autogpt-app://prompt?text=first&text=second")?.text).toBe("first");
  expect(parsePromptLink("autogpt-app://prompt?expert=expert-1&text=%E0%A4%A")).toEqual({
    expertID: "expert-1",
    text: "",
    dictate: false,
  });
});

test("cuts a long message without splitting an emoji", () => {
  const long = "👍".repeat(MAX_PROMPT_LENGTH + 20);
  const text = parsePromptLink(`autogpt-app://prompt?text=${encodeURIComponent(long)}`)?.text;
  expect(Array.from(text ?? "")).toHaveLength(MAX_PROMPT_LENGTH);
  expect(text).toBe("👍".repeat(MAX_PROMPT_LENGTH));
});

test("asks for dictation only when the link says so", () => {
  expect(parsePromptLink("autogpt-app://prompt?dictate=1")?.dictate).toBe(true);
  expect(parsePromptLink("autogpt-app://prompt?dictate=true")?.dictate).toBe(true);
  expect(parsePromptLink("autogpt-app://prompt?dictate=0")?.dictate).toBe(false);
});

test("leaves every other link alone", () => {
  for (const url of [
    "autogpt-app://integrations/oauth?code=abc",
    "autogpt-app://auth/microsoft?code=abc",
    "autogpt-app://prompts?text=Hi",
    "https://example.com/prompt?text=Hi",
    "autogpt-app://chat/prompt?text=Hi",
  ]) {
    expect(parsePromptLink(url)).toBeNull();
  }
});
