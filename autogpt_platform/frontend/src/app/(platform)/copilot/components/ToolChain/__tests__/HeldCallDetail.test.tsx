import { render, screen } from "@/tests/integrations/test-utils";
import { expect, test } from "vitest";
import { ChatCopyContext } from "../../ChatMessagesContainer/ChatCopyContext";
import { HeldCallDetail } from "../HeldCallRowParts";
import type { HeldRowInfo, HeldState } from "../heldRow";

function detail(
  state: HeldState,
  answerer?: string | null,
  read: boolean = false,
) {
  const held: HeldRowInfo = { state, reviewId: null, read };
  const view = <HeldCallDetail held={held} showArgs={false} />;
  return render(
    answerer === undefined ? (
      view
    ) : (
      <ChatCopyContext value={{ answerer, tasksOn: false }}>
        {view}
      </ChatCopyContext>
    ),
  );
}

// Outside a chat, or in a chat with tasks off, the notes read as on dev.
test.each([
  ["waiting", false, "Nothing has run yet. Otto carried on without it."],
  ["rejected", false, "You rejected this, so it didn't run. Otto was told."],
  [
    "expired",
    false,
    "Approved, but it didn't run within an hour, so the approval lapsed. Ask Otto to try again.",
  ],
  [
    "closed",
    false,
    "It couldn't be carried out, so nothing ran. Ask Otto to try again if it's still needed.",
  ],
  [
    "not-run",
    false,
    "Otto couldn't open an approval for this, so nothing ran.",
  ],
  [
    "waiting",
    true,
    "Nothing from it has reached Otto yet. Otto carried on without it.",
  ],
  ["rejected", true, "You kept this out, so Otto never saw it."],
  [
    "unknown",
    true,
    "It isn't clear whether this reached Otto. Check before relying on it.",
  ],
] as const)(
  "with no chat's name, %s (read %s) names Otto",
  (state, read, text) => {
    detail(state, undefined, read);
    expect(screen.getByText(text)).toBeDefined();
  },
);

test.each([
  ["waiting", false, "Nothing has run yet. Max carried on without it."],
  ["rejected", false, "You rejected this, so it didn't run. Max was told."],
  [
    "expired",
    false,
    "Approved, but it didn't run within an hour, so the approval lapsed. Ask Max to try again.",
  ],
  [
    "closed",
    false,
    "It couldn't be carried out, so nothing ran. Ask Max to try again if it's still needed.",
  ],
  ["not-run", false, "Max couldn't open an approval for this, so nothing ran."],
  [
    "waiting",
    true,
    "Nothing from it has reached Max yet. Max carried on without it.",
  ],
  ["rejected", true, "You kept this out, so Max never saw it."],
  [
    "unknown",
    true,
    "It isn't clear whether this reached Max. Check before relying on it.",
  ],
] as const)("in Max's chat, %s (read %s) names Max", (state, read, text) => {
  detail(state, "Max", read);
  expect(screen.getByText(text)).toBeDefined();
  expect(screen.queryByText(/Otto/)).toBeNull();
});

test.each([
  ["waiting", false, "Nothing has run yet."],
  ["rejected", false, "You rejected this, so it didn't run."],
  [
    "expired",
    false,
    "Approved, but it didn't run within an hour, so the approval lapsed. Ask again if it's still needed.",
  ],
  [
    "closed",
    false,
    "It couldn't be carried out, so nothing ran. Ask again if it's still needed.",
  ],
  ["not-run", false, "No approval could be opened for this, so nothing ran."],
  ["waiting", true, "Nothing from it has been passed on yet."],
  ["rejected", true, "You kept this out, so it was never passed on."],
  [
    "unknown",
    true,
    "It isn't clear whether this was passed on. Check before relying on it.",
  ],
] as const)(
  "while the chat's Expert loads, %s (read %s) names no one",
  (state, read, text) => {
    detail(state, null, read);
    expect(screen.getByText(text)).toBeDefined();
    expect(screen.queryByText(/Otto/)).toBeNull();
  },
);
