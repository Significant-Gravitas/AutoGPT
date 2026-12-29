import { fireEvent, render, screen } from "@testing-library/react-native";

import type { PendingReview } from "@/lib/api/reviews";

import { ApprovalSheet } from "../components/ApprovalSheet/ApprovalSheet";
import { PendingCard } from "../components/PendingCard";
import { reviewAnswer, toApprovalItem, type ApprovalItem } from "../helpers";

jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("react-native-keyboard-controller", () =>
  jest.requireActual("react-native-keyboard-controller/jest"),
);

// As the server writes them (copilot/gate/card_fixture_test.py).
function card(payload: Record<string, unknown>): ApprovalItem {
  const review: PendingReview = {
    node_exec_id: "copilot-node-gate-local_pc_computer:a",
    graph_exec_id: null,
    session_id: "s1",
    payload: {
      tool: "local_pc_computer",
      fields: [
        { key: "tool", label: "Tool", format: null },
        { key: "arguments", label: "Arguments", format: null },
      ],
      mode: "auto",
      reason_kind: "subject",
      chat_rules_allowed: ["allow", "judge"],
      ...payload,
    },
    status: "WAITING",
    created_at: "2026-12-26T10:00:00Z",
  };
  return toApprovalItem(review);
}

const computerUse = card({
  arguments: { tool: "get_window_state", arguments: { pid: 4821, window_id: 12 } },
  subject: {
    kind: "local_pc_computer",
    key: "local_pc_computer:use@machine-1@org-1",
    name: "computer use on “OFFICE-PC” in Acme",
  },
  reason: "Otto can see what is on this computer's screen, and click and type in its apps.",
  approve_covers_chat: true,
  headline: { ask: "Use your computer", object: "OFFICE-PC", object_key: null },
  preview: {
    ask: "Use your computer",
    object: "OFFICE-PC",
    tables: [],
    covers: ["tool", "arguments", "timeout_seconds"],
  },
});
const clipboard = card({
  arguments: { tool: "clipboard_write", arguments: { text: "INV-2044" } },
  subject: {
    kind: "local_pc_computer",
    key: "local_pc_computer:clipboard@machine-1@org-1",
    name: "clipboard use on “OFFICE-PC”",
  },
  reason: "Otto can read this computer's clipboard and put text on it.",
  approve_covers_chat: false,
  headline: { ask: "Use your computer's clipboard", object: "OFFICE-PC", object_key: null },
  preview: {
    ask: "Use your computer's clipboard",
    object: "OFFICE-PC",
    tables: [],
    covers: [],
  },
});

const DRIVER_WORDS = /get_window_state|4821|Window id/i;

test("the card says its yes is for the chat, and nothing of the driver's call", async () => {
  const onApprove = jest.fn();
  await render(
    <PendingCard
      item={computerUse}
      status="idle"
      failed={false}
      onOpen={jest.fn()}
      onApprove={onApprove}
      onReject={jest.fn()}
    />,
  );

  expect(screen.getByText(/^Otto can see what is on this computer's screen/)).toBeTruthy();
  expect(screen.queryByText(DRIVER_WORDS)).toBeNull();
  await fireEvent.press(
    screen.getByRole("button", { name: "Approve for this chat: Use your computer OFFICE-PC" }),
  );
  expect(onApprove).toHaveBeenCalledTimes(1);
});

test("so does the full request, whose menu names the computer and the organization", async () => {
  const onAnswer = jest.fn();
  await render(
    <ApprovalSheet
      item={computerUse}
      status="idle"
      failed={false}
      who="Otto"
      onAnswer={onAnswer}
      onClose={jest.fn()}
    />,
  );

  expect(screen.queryByText(DRIVER_WORDS)).toBeNull();
  expect(
    screen.getByText("Approve computer use on “OFFICE-PC” in Acme from now on"),
  ).toBeTruthy();
  await fireEvent.press(screen.getByRole("button", { name: "Approve for this chat" }));
  expect(onAnswer).toHaveBeenCalledWith(computerUse, true);
  // What the button says is what is sent.
  expect(reviewAnswer(computerUse, true)).toEqual({
    node_exec_id: "copilot-node-gate-local_pc_computer:a",
    approved: true,
    chat_rule: "allow",
    chat_rule_scope: "chat",
  });
});

test("a pick from the menu is what is sent, and a no sends no rule", () => {
  expect(reviewAnswer(computerUse, true, "judge", "expert")).toMatchObject({
    chat_rule: "judge",
    chat_rule_scope: "expert",
  });
  expect(reviewAnswer(computerUse, false)).toEqual({
    node_exec_id: "copilot-node-gate-local_pc_computer:a",
    approved: false,
    chat_rule: null,
  });
});

test("a card for one call sends a yes to that call only", () => {
  expect(reviewAnswer(clipboard, true)).toEqual({
    node_exec_id: "copilot-node-gate-local_pc_computer:a",
    approved: true,
    chat_rule: null,
  });
});

test("the clipboard's card is for its one call and shows what it will do", async () => {
  await render(
    <PendingCard
      item={clipboard}
      status="idle"
      failed={false}
      onOpen={jest.fn()}
      onApprove={jest.fn()}
      onReject={jest.fn()}
    />,
  );

  expect(screen.getByText("Approve")).toBeTruthy();
  expect(screen.queryByText("Approve for this chat")).toBeNull();
  expect(screen.getByText(/INV-2044/)).toBeTruthy();
});
