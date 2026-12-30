import { describe, expect, test } from "vitest";
import { showsSignIn, type ChatRow } from "../rowFacts";
import { assistantRow, userRow } from "./fixtures";

function replyWith(output: unknown, type = "tool-run_block") {
  const row = assistantRow(3, "I need an account first.");
  return {
    ...row,
    parts: [
      ...row.parts,
      {
        type,
        toolCallId: "call-run",
        state: "output-available",
        input: {},
        output,
      },
    ],
  } as ChatRow;
}

// The chat reads its tasks every 3 s while the running reply shows a
// sign-in, so its card turns to Needs you during the reply.
describe("showsSignIn", () => {
  test.each([
    ["setup_requirements", "an object"],
    ["need_login", "an object"],
  ])("a %s answer as %s", (type) => {
    expect(showsSignIn(replyWith({ type, message: "Connect it" }))).toBe(true);
  });

  test.each(["setup_requirements", "need_login"])(
    "a %s answer as JSON text, as a saved row holds it",
    (type) => {
      expect(
        showsSignIn(replyWith(JSON.stringify({ type, message: "Connect it" }))),
      ).toBe(true);
    },
  );

  test("from any tool", () => {
    const row = replyWith({ type: "setup_requirements" }, "tool-run_mcp_tool");
    expect(showsSignIn(row)).toBe(true);
  });

  test.each([
    ["another answer", replyWith({ type: "block_output" })],
    ["text that is not JSON", replyWith("setup_requirements")],
    ["a reply with no tools", assistantRow(3, "Connect your apps")],
    ["the person's own message", userRow(3, "setup_requirements")],
    ["no reply yet", undefined],
  ])("nothing for %s", (_, row) => {
    expect(showsSignIn(row)).toBe(false);
  });
});
