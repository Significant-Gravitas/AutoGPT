import { fireEvent, render, screen, within } from "@testing-library/react-native";
import { Dimensions, ScrollView, StyleSheet, type ScrollViewInstance } from "react-native";
import { useKeyboardState } from "react-native-keyboard-controller";

import type { PendingReview } from "@/lib/api/reviews";

import { ApprovalQueue } from "../ApprovalQueue";
import { ApprovalSheet } from "../components/ApprovalSheet/ApprovalSheet";
import { PendingCard } from "../components/PendingCard";
import { reasonLine, toApprovalItem, type ApprovalItem } from "../helpers";
import { useApprovalQueue } from "../useApprovalQueue";

jest.mock("react-native-safe-area-context", () =>
  jest.requireActual("react-native-safe-area-context/jest/mock").default,
);
jest.mock("react-native-keyboard-controller", () =>
  jest.requireActual("react-native-keyboard-controller/jest"),
);

jest.mock("../useApprovalQueue", () => ({ useApprovalQueue: jest.fn() }));

const COMMAND = "cd billing && python3 remind.py\necho done";
const WORDS = {
  title: "Email a reminder to every late customer",
  does: "Emails each customer whose invoice is more than 14 days late.",
  undo: "Sent emails can't be taken back.",
};
const READ = "It runs code from “remind.py”, which the check read.";
const UNREAD =
  "It runs code from “remind.py”, which nobody has checked. Look at it before you approve.";
const FOOTNOTE = "Automatic summary. It can be wrong; the exact command is below.";

// As the server writes them since #18778 (copilot/gate/card_fixture_test.py there).
function card(payload: Record<string, unknown> = {}, id = "a"): ApprovalItem {
  const review: PendingReview = {
    node_exec_id: `copilot-node-gate-bash_exec:${id}`,
    graph_exec_id: null,
    session_id: "s1",
    payload: {
      tool: "bash_exec",
      arguments: { command: COMMAND, timeout: 120 },
      fields: [
        { key: "command", label: "Command", format: null },
        { key: "timeout", label: "Time limit", format: "seconds" },
      ],
      headline: { ask: "Run a command on a cloud computer", object: null },
      subject: { kind: "tool", key: "bash_exec", name: "Run a command on a cloud computer" },
      reason: "You didn't ask for this, so Otto is asking first.",
      reason_kind: "subject",
      details: [],
      plain_words: WORDS,
      plain_words_missing: null,
      folded: { fields: ["command", "timeout"], lines: [READ] },
      chat_rules_allowed: ["allow", "judge"],
      ...payload,
    },
    status: "WAITING",
    created_at: "2026-12-26T10:00:00Z",
  };
  return toApprovalItem(review);
}

const NO_WORDS = { plain_words: null, plain_words_missing: "refused", folded: null };

function withoutWords(why: string) {
  return card({ ...NO_WORDS, plain_words_missing: why, details: [READ] });
}

// Its arguments are not all code: the others say what the call acts on.
function onADatabase() {
  return card({
    arguments: { sql: "DELETE FROM orders", database: "shop-live" },
    fields: [],
    folded: { fields: ["sql"], lines: [] },
  });
}

async function renderCard(item: ApprovalItem, onOpen: () => void = jest.fn()) {
  await render(
    <PendingCard
      item={item}
      status="idle"
      failed={false}
      onOpen={onOpen}
      onApprove={jest.fn()}
      onReject={jest.fn()}
    />,
  );
}

function queueOf(...pending: ApprovalItem[]) {
  jest.mocked(useApprovalQueue).mockReturnValue({
    pending,
    receipts: [],
    openItem: null,
    canContinue: false,
    isContinuing: false,
    isSettled: false,
    elsewhereFollowKey: null,
    statusOf: () => "idle",
    hasFailed: () => false,
    open: jest.fn(),
    close: jest.fn(),
    answer: jest.fn(),
    continueNow: jest.fn(),
    clearReceipts: jest.fn(),
  });
  return (
    <ApprovalQueue
      sessionID="s1"
      isBusy={false}
      recipientName="Otto"
      onTurnFollows={jest.fn()}
      onToast={jest.fn()}
    />
  );
}

function sheet(item: ApprovalItem) {
  return (
    <ApprovalSheet
      item={item}
      status="idle"
      failed={false}
      who="Otto"
      onAnswer={jest.fn()}
      onClose={jest.fn()}
    />
  );
}

it("says on the small card what a command does and what can't be undone, not the command", async () => {
  await renderCard(card());

  expect(screen.getByText("What it does (automatic summary, can be wrong)")).toBeTruthy();
  expect(screen.getByText(WORDS.title)).toBeTruthy();
  expect(screen.getByText(WORDS.undo)).toBeTruthy();
  expect(screen.queryByText(/remind\.py/)).toBeNull();
});

it.each([
  ["half of the window", false, 1 / 2],
  ["a third of it with the keyboard open", true, 1 / 3],
])("keeps a long request to less than %s, where it scrolls", async (_, isTyping, most) => {
  jest.mocked(useKeyboardState).mockReturnValueOnce(isTyping);
  await renderCard(card());

  const request = screen.getByTestId("held-request");
  const { maxHeight } = StyleSheet.flatten(request.props.style);
  const share = maxHeight / Dimensions.get("window").height;
  expect(share).toBeLessThan(most);
  expect(share).toBeGreaterThan(most / 2);
  expect(within(request).queryByText("Approve")).toBeNull();
});

it("shows its scroll bar when it opens and when its room changes", async () => {
  const { prototype } = ScrollView as unknown as { prototype: ScrollViewInstance };
  const shown = jest.spyOn(prototype, "flashScrollIndicators").mockClear();
  await renderCard(card());
  expect(shown).not.toHaveBeenCalled();

  await fireEvent(screen.getByTestId("held-request"), "layout");

  expect(shown).toHaveBeenCalledTimes(1);
  shown.mockRestore();
});

it("opens the full request when the small card is tapped", async () => {
  const onOpen = jest.fn();
  await renderCard(card(), onOpen);

  await fireEvent.press(screen.getByHintText("Shows the full request"));

  expect(onOpen).toHaveBeenCalledTimes(1);
});

it("says what is known of the call before what a model says of it", async () => {
  await renderCard(
    card({
      arguments: { sql: "DELETE FROM orders", database: "shop-live" },
      fields: [],
      folded: { fields: ["sql"], lines: [] },
      details: [UNREAD],
    }),
  );

  const lines = screen.getAllByText(/./);
  const order = [UNREAD, "Database: shop-live", WORDS.title, WORDS.undo].map((line) =>
    lines.indexOf(screen.getByText(line)),
  );
  expect(order).toEqual([...order].sort((a, b) => a - b));
  expect(order).not.toContain(-1);
});

it("starts the next request at its top, however far the last one was scrolled", async () => {
  await render(queueOf(card(), card({}, "b")));
  const last = screen.getByTestId("held-request");

  await screen.rerender(queueOf(card({}, "b"), card({}, "c")));
  const next = screen.getByTestId("held-request");
  await screen.rerender(queueOf(card({}, "b")));

  expect(next).not.toBe(last);
  // Another one that comes or goes behind it moves nothing.
  expect(screen.getByTestId("held-request")).toBe(next);
});

it("says on the small card, which can be answered there, what nobody has checked", async () => {
  await renderCard(card({ details: [UNREAD] }));

  expect(screen.getByText(UNREAD)).toBeTruthy();
});

it("cuts no reason short on the small card, as its end can say what nobody could read", async () => {
  const reason = `You didn't ask for this. The check couldn't read ${"“a.sh”, ".repeat(9)}“b.sh”.`;
  await renderCard(card({ reason }));

  expect(screen.getByText(reason).props.numberOfLines).toBeUndefined();
});

it("keeps what the call acts on in view, on the small card and in the full request", async () => {
  await renderCard(onADatabase());
  expect(screen.getByText("Database: shop-live")).toBeTruthy();

  await render(sheet(onADatabase()));
  expect(screen.getByText("shop-live")).toBeTruthy();
  expect(screen.queryByText("DELETE FROM orders")).toBeNull();

  await fireEvent.press(screen.getByRole("button", { name: "Show the code" }));
  expect(screen.getByText("DELETE FROM orders")).toBeTruthy();
  expect(screen.getAllByText("shop-live")).toHaveLength(1);
});

it("folds nothing away where the code is one with what it acts on", async () => {
  const input = { sql: "DELETE FROM orders", database: "shop-live" };
  const whole = card({ arguments: { input }, fields: [], folded: { fields: [], lines: [] } });
  await render(sheet(whole));

  expect(screen.getByText(WORDS.does)).toBeTruthy();
  expect(screen.getByText("Sql: DELETE FROM orders, Database: shop-live")).toBeTruthy();
  expect(screen.queryByRole("button", { name: /^Show the/ })).toBeNull();
});

it.each([
  ["the server folds nothing", { folded: undefined }],
  ["what it folds stands elsewhere on the card", { preview: { covers: ["command", "timeout"] } }],
])("has no toggle where %s", async (_, payload) => {
  await render(sheet(card(payload)));

  expect(screen.getByText(WORDS.does)).toBeTruthy();
  expect(screen.queryByRole("button", { name: /^Show the/ })).toBeNull();
});

it("shows the start of the command on the small card where nothing says what it does", async () => {
  await renderCard(withoutWords("refused"));

  expect(screen.getByText(/^Command: cd billing/)).toBeTruthy();
  expect(screen.queryByText(/What it does/)).toBeNull();
});

it("says there what nobody has checked also where nothing says what it does", async () => {
  await renderCard(card({ ...NO_WORDS, details: [UNREAD] }));

  expect(screen.getByText(UNREAD)).toBeTruthy();
});

it.each([{}, { ...WORDS, does: "" }, { ...WORDS, title: 4 }])(
  "counts a summary that is not whole as none, and folds nothing away: %j",
  async (words) => {
    const item = card({ plain_words: words });
    await renderCard(item);
    expect(screen.getByText(/^Command: cd billing/)).toBeTruthy();

    await render(sheet(item));
    const none = "No plain-words summary for this one. The exact command is below.";
    for (const line of [none, COMMAND, READ]) expect(screen.getByText(line)).toBeTruthy();
    expect(screen.queryByText(/What it does/)).toBeNull();
    expect(screen.queryByRole("button", { name: /^Show the/ })).toBeNull();
  },
);

it("keeps the command one tap away in the full request", async () => {
  await render(sheet(card({ details: [UNREAD] })));

  for (const line of [WORDS.title, WORDS.does, WORDS.undo, FOOTNOTE, UNREAD])
    expect(screen.getByText(line)).toBeTruthy();
  expect(screen.queryByText(COMMAND)).toBeNull();
  expect(screen.queryByText(READ)).toBeNull();
  expect(screen.queryByText("2 minutes")).toBeNull();

  await fireEvent.press(screen.getByRole("button", { name: "Show the command" }));
  for (const line of [COMMAND, READ, "2 minutes"])
    expect(screen.getByText(line)).toBeTruthy();

  await fireEvent.press(screen.getByRole("button", { name: "Hide the command" }));
  expect(screen.queryByText(COMMAND)).toBeNull();
});

it("says of a command that the server cut short that it is", async () => {
  await render(sheet(card({ clipped: ["command"] })));

  expect(screen.getByRole("button", { name: "Show the command (shortened)" })).toBeTruthy();
  expect(
    screen.getByText("Automatic summary. It can be wrong; the start of the command is below."),
  ).toBeTruthy();

});

it.each([
  [{ command: COMMAND, env: "x" }, "command", "start of the command"],
  [{ command: COMMAND, env: "x" }, "env", "exact command"],
  // The code can be anywhere in it.
  [{ input: { sql: "DELETE" } }, "input", "start of the code"],
])("nor calls it exact where no summary does: %j, %s cut short", async (args, cut, below) => {
  await render(sheet(card({ ...NO_WORDS, arguments: args, fields: [], clipped: [cut] })));

  const none = `No plain-words summary for this one. The ${below} is below.`;
  expect(screen.getByText(none)).toBeTruthy();
});

it("folds the next request again", async () => {
  await render(sheet(card()));
  await fireEvent.press(screen.getByRole("button", { name: "Show the command" }));

  await screen.rerender(sheet(card({}, "b")));

  expect(screen.queryByText(COMMAND)).toBeNull();
});

it("shows the command, and says so, where nothing could say what it does", async () => {
  await render(sheet(withoutWords("timeout")));

  expect(
    screen.getByText("No plain-words summary for this one. The exact command is below."),
  ).toBeTruthy();
  expect(screen.getByText(COMMAND)).toBeTruthy();
  expect(screen.getByText(READ)).toBeTruthy();
  expect(screen.queryByRole("button", { name: /the command$/ })).toBeNull();
});

it("leaves a request from before the words, or with no code, as it was", async () => {
  const before = { plain_words: undefined, plain_words_missing: undefined, folded: undefined };
  await render(sheet(card({ ...before, details: undefined })));

  expect(screen.getByText(COMMAND)).toBeTruthy();
  expect(screen.queryByText(/plain-words|What it does/)).toBeNull();
});

it("calls code that is no command code", async () => {
  const code = { arguments: { code: "print(1)" }, folded: { fields: ["code"], lines: [] } };
  await render(sheet(card({ ...code, fields: [] })));

  expect(screen.getByRole("button", { name: "Show the code" })).toBeTruthy();
});

it("says why the check asks as the server wrote it", () => {
  expect(reasonLine(card())).toBe("You didn't ask for this, so Otto is asking first.");
});
