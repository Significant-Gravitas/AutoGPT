import { http, HttpResponse } from "msw";
import { expect, test, vi } from "vitest";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CopilotPendingReviews } from "../../CopilotPendingReviews/CopilotPendingReviews";
import { CHAT_SESSION, folder, heldReview, realCard } from "./fixtures";

const REMINDER = {
  title: "Email a reminder to every late customer",
  does: "Emails each customer whose invoice is more than 14 days late.",
  undo: "Sent emails can't be taken back.",
};

// `fields`: the arguments that the words speak for, as the server names them.
function explained(
  args: Record<string, unknown>,
  fields = Object.keys(args),
  extra: Record<string, unknown> = {},
) {
  return heldReview({
    id: "code",
    tool: "bash_exec",
    args,
    extra: { plain_words: REMINDER, folded: { fields, lines: [] }, ...extra },
  });
}

function commandOf(review: PendingHumanReviewModel) {
  return (review.payload as { arguments: { command: string } }).arguments
    .command;
}

function shownCode() {
  return [...document.querySelectorAll("pre")].map((pre) => pre.textContent);
}

async function renderChat(...reviews: PendingHumanReviewModel[]) {
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
      HttpResponse.json(reviews),
    ),
  );
  render(
    <CopilotChatActionsProvider onSend={vi.fn()} onBackendTurn={vi.fn()}>
      <CopilotPendingReviews
        organizationId={null}
        teamId={null}
        chatSessionId={CHAT_SESSION}
      />
    </CopilotChatActionsProvider>,
  );
  return screen.findByRole("region", { name: "Waiting for you" });
}

test("a command's card says what it does, and keeps the command one tap away", async () => {
  const review = realCard("Explained Command");
  await renderChat(review);

  const words = (review.payload as { plain_words: typeof REMINDER })
    .plain_words;
  expect(screen.getByText("What it does")).toBeDefined();
  expect(screen.getByText(words.title)).toBeDefined();
  expect(screen.getByText(words.does)).toBeDefined();
  expect(screen.getByText(words.undo)).toBeDefined();
  expect(
    screen.getByText(
      "Automatic summary. It can be wrong; the exact command is below.",
    ),
  ).toBeDefined();
  expect(shownCode()).toEqual([]);

  const lines = commandOf(review).split("\n").length;
  const show = screen.getByRole("button", {
    name: `Show the command (${lines} lines)`,
  });
  expect(show.getAttribute("aria-expanded")).toBe("false");
  fireEvent.click(show);

  expect(shownCode()).toEqual([commandOf(review)]);
  fireEvent.click(screen.getByRole("button", { name: "Hide the command" }));
  expect(shownCode()).toEqual([]);
  expect(screen.getByText(words.title)).toBeDefined();
});

test("the check's note and the files a command runs are with the command", async () => {
  await renderChat(realCard("Command On Your Computer"));
  const lines = [
    "The check's note: “Can't be undone, and wasn't named in the request.”",
    "It runs code from “/Users/sam/Pictures/dupes.py”, which the check read.",
  ];

  lines.forEach((line) => expect(screen.queryByText(line)).toBeNull());
  fireEvent.click(screen.getByRole("button", { name: "Show the command" }));
  lines.forEach((line) => expect(screen.getByText(line)).toBeDefined());
});

test("what nobody has checked is said beside the words, not under the command", async () => {
  await renderChat(realCard("Unchecked Command"));

  expect(
    screen.getByText(
      "It runs code from “/home/user/app/move.sh”, which nobody has checked. Look at it before you approve.",
    ),
  ).toBeDefined();
  expect(shownCode()).toEqual([]);
});

test("what a call acts on stays in view, and only its code is a tap away", async () => {
  const sql = "DELETE FROM orders;";
  await renderChat(
    explained({ sql, database: "shop-live", timeout: 30 }, ["sql", "timeout"]),
  );

  expect(screen.getByText("shop-live")).toBeDefined();
  expect(shownCode()).toEqual([]);
  expect(screen.queryByText("Timeout")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Show the code" }));
  expect(shownCode()).toEqual([sql]);
  expect(screen.getByText("Timeout")).toBeDefined();
  expect(screen.getAllByText("shop-live")).toHaveLength(1);
});

test("a script for the apps on the person's computer is a tap away", async () => {
  const review = realCard("Explained Script");
  await renderChat(review);
  const lineOfIt = /"Place your order" \}\);\n/;
  const said = screen.getByRole("button", { name: "Show the code" });

  expect(
    screen.getByRole("heading", { name: "Run a script on your computer" }),
  ).toBeDefined();
  expect(document.body.textContent).not.toContain("cua.getApp");
  fireEvent.click(said);
  expect(screen.getByText("Arguments")).toBeDefined();
  expect(document.body.textContent).toMatch(lineOfIt);
});

test("an outside tool's call stands below what it does as it did without that", async () => {
  await renderChat(realCard("Explained Outside Tool"));

  expect(
    screen.getByText(
      "Raise prices 8% on active chairs and tables in live shop",
    ),
  ).toBeDefined();
  expect(
    screen.getByText(
      "Automatic summary. It can be wrong; the exact code is below.",
    ),
  ).toBeDefined();
  expect(screen.getByText("Input")).toBeDefined();
  expect(screen.getByText(/"project_id": "shop-live"/)).toBeDefined();
  expect(screen.queryByRole("button", { name: /^Show the/ })).toBeNull();
});

test("a command that nothing could explain says so and is shown", async () => {
  const review = realCard("Command Without Words");
  await renderChat(review);

  expect(
    screen.getByText(
      "No plain-words summary for this one. The exact command is below.",
    ),
  ).toBeDefined();
  expect(screen.getByText(/^The check's note: /)).toBeDefined();
  expect(shownCode()).toEqual([commandOf(review)]);
  expect(screen.queryByText("What it does")).toBeNull();
  expect(screen.queryByRole("button", { name: /^(Show|Hide) the/ })).toBeNull();
});

test("a card from before the words looks as it did", async () => {
  const review = realCard("Checked Command");
  await renderChat(review);

  expect(shownCode()).toEqual([commandOf(review)]);
  expect(screen.queryByText("What it does")).toBeNull();
  expect(screen.queryByText(/plain-words summary/)).toBeNull();
});

test("code that is no command is called code", async () => {
  await renderChat(explained({ code: "a = 1\nb = 2" }));

  expect(
    screen.getByText(
      "Automatic summary. It can be wrong; the exact code is below.",
    ),
  ).toBeDefined();
  fireEvent.click(
    screen.getByRole("button", { name: "Show the code (2 lines)" }),
  );
  expect(screen.getByRole("button", { name: "Hide the code" })).toBeDefined();
});

test.each([
  // Not its lines: the card has not all of them.
  ["command", "Show the command (shortened)", "start of the command"],
  ["note", "Show the command (2 lines)", "exact command"],
])(
  "a call whose %s the server cut short says so of what is folded",
  async (key, name, below) => {
    await renderChat(
      explained(
        { command: "echo 1\necho 2", note: "A long note" },
        ["command"],
        { clipped: [key] },
      ),
    );

    expect(screen.getByRole("button", { name })).toBeDefined();
    const caveat = `Automatic summary. It can be wrong; the ${below} is below.`;
    expect(screen.getByText(caveat)).toBeDefined();
  },
);

test.each([
  [{ command: "echo 1", note: "x" }, "command", "start of the command"],
  [{ command: "echo 1", note: "x" }, "note", "exact command"],
  // The code can be anywhere in it.
  [{ input: { sql: "DELETE" } }, "input", "start of the code"],
])(
  "so does one that nothing could explain: %j, %s cut short",
  async (args, cut, below) => {
    const extra = { plain_words_missing: "too_long", clipped: [cut] };
    await renderChat(heldReview({ id: "code", tool: "x", args, extra }));

    const none = `No plain-words summary for this one. The ${below} is below.`;
    expect(screen.getByText(none)).toBeDefined();
  },
);

test("in a long list each command's line says what it does", async () => {
  const queue = await renderChat(
    explained({ command: "python remind.py" }),
    ...["A", "B", "C"].map((name) => folder(name, name)),
  );
  const [line, ...others] = within(queue).getAllByRole("listitem");

  expect(
    within(line).getByText(`Automatic summary: ${REMINDER.title}`),
  ).toBeDefined();
  expect(within(line).queryByText(REMINDER.does)).toBeNull();
  // Its words alone don't answer it: the card is a tap away.
  expect(within(line).queryByRole("button", { name: "Approve" })).toBeNull();
  expect(others).toHaveLength(3);
  fireEvent.click(within(line).getByRole("button", { name: "Review" }));
  expect(screen.getByText(REMINDER.does)).toBeDefined();
});

test("a call is not answered from a list by its summary alone", async () => {
  const preview = { ask: "Run a script", tables: [], covers: ["arguments"] };
  const script = { arguments: { script: "press('Send')" } };
  const queue = await renderChat(
    explained(script, [], { preview }),
    ...["A", "B", "C"].map((name) => folder(name, name)),
  );
  const [line] = within(queue).getAllByRole("listitem");

  expect(within(line).getByRole("button", { name: "Review" })).toBeDefined();
  expect(within(line).queryByRole("button", { name: "Approve" })).toBeNull();
});
