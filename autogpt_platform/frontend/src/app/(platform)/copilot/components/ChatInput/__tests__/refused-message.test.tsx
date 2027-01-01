import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { useState } from "react";
import { beforeEach, expect, it, vi } from "vitest";

import { giveBackRefused } from "../../../helpers/backInComposer";
import {
  MAX_ATTACHMENTS,
  type WorkspaceAttachment,
} from "../../../helpers/workspaceAttachments";
import {
  readMentionEditor,
  selectionOf,
} from "../../CredentialMention/editorHelpers";
import { serializeCredentialMention } from "../../CredentialMention/helpers";
import { ChatInput } from "../ChatInput";

// A message that didn't go out comes back to its own chat's box, above what was
// typed since, without getting in the way of the typing.

const PRICES = file("file-1", "prices.pdf");
const CAP_NOTICE = `Up to ${MAX_ATTACHMENTS} attachments per message — 1 not added`;

function file(fileId: string, name: string) {
  return {
    kind: "workspace" as const,
    fileId,
    name,
    mimeType: "application/pdf",
  };
}

function files(name: string, count: number) {
  return Array.from({ length: count }, (_, i) =>
    file(`${name}-${i}`, `${name}-${i}.pdf`),
  );
}

/** What the chat's error banner says after the reason of `error`. */
function whereItIs(error: Error) {
  const { givenBack } = useCopilotUIStore.getState();
  return givenBack?.error === error ? givenBack.sentence : null;
}

const onSend = vi.fn();

beforeEach(() => {
  onSend.mockReset();
  useCopilotUIStore.setState({ refusedMessages: {} });
});

function open(sessionId: string) {
  return render(<ChatInput sessionId={sessionId} onSend={onSend} />);
}

function box() {
  return screen.getByLabelText<HTMLTextAreaElement>("Chat message input");
}

function type(value: string) {
  fireEvent.change(box(), { target: { value } });
}

function refuse(
  sessionId: string,
  text: string,
  ...attachments: WorkspaceAttachment[]
) {
  act(() =>
    useCopilotUIStore
      .getState()
      .giveBackRefused(sessionId, { text, attachments }),
  );
}

it("goes above the words typed since, with its file, and the caret stays in them", async () => {
  open("chat-1");
  type("And the totals");
  box().focus();
  box().setSelectionRange(3, 7);
  refuse("chat-1", "Use these prices", PRICES);

  const above = "Use these prices\n\n";
  expect(box().value).toBe(`${above}And the totals`);
  expect(await screen.findByText("prices.pdf")).toBeDefined();
  expect(box().selectionStart).toBe(above.length + 3);
  expect(box().selectionEnd).toBe(above.length + 7);

  await expectTypingKept(box(), " new", above.length + 3);
  expect(box().value).toBe(`${above}And new the totals`);
});

it.each([
  ["another message", "And "],
  ["nothing yet", ""],
])("waits for a word being composed to end, after %s", (_, typed) => {
  open("chat-1");
  type(typed);
  box().focus();
  fireEvent.compositionStart(box());
  type(`${typed}にほ`);
  refuse("chat-1", "Use these prices", PRICES);
  expect(box().value).toBe(`${typed}にほ`);
  type(`${typed}日本`);
  expect(box().value).toBe(`${typed}日本`);

  fireEvent.compositionEnd(box());
  expect(box().value).toBe(`Use these prices\n\n${typed}日本`);
  expect(box().selectionStart).toBe(box().value.length);
});

it("keeps the caret in a message that names a connection", () => {
  const token = serializeCredentialMention({
    credentialId: "cred-1",
    provider: "github",
    name: "Work",
  });
  open("chat-1");
  type("And the totals");
  box().focus();
  box().setSelectionRange(3, 3);
  refuse("chat-1", `Ask ${token}`);

  const editor = box();
  expect(editor instanceof HTMLTextAreaElement).toBe(false);
  const above = `Ask ${token}\n\n`;
  expect(readMentionEditor(editor)).toBe(`${above}And the totals`);
  expect(selectionOf(editor)?.start).toBe(above.length + 3);
});

it("fills an empty box, and the caret goes to it", () => {
  open("chat-1");
  refuse("chat-1", "Use these prices", PRICES);
  expect(box().value).toBe("Use these prices");
  expect(document.activeElement).toBe(box());
});

it("joins a file attached in the meantime", async () => {
  open("chat-1");
  const notes = new File(["x"], "notes.pdf", { type: "application/pdf" });
  fireEvent.paste(box(), {
    clipboardData: { files: [notes], items: [], getData: () => "" },
  });
  await screen.findByText("notes.pdf");
  refuse("chat-1", "", PRICES);
  expect(await screen.findByText("prices.pdf")).toBeDefined();
  expect(screen.getByText("notes.pdf")).toBeDefined();
});

it("gives back two that came while the chat was closed, in their order", async () => {
  refuse("chat-1", "First", ...files("first", 1));
  refuse("chat-1", "Second", ...files("second", 1));
  open("chat-1");
  expect(box().value).toBe("First\n\nSecond");
  const names = await screen.findAllByText(/^(first|second)-0\.pdf$/);
  expect(names.map((name) => name.textContent)).toEqual([
    "first-0.pdf",
    "second-0.pdf",
  ]);
});

it("waits for room for all of its files", async () => {
  open("chat-1");
  refuse("chat-1", "First", ...files("first", MAX_ATTACHMENTS));
  refuse("chat-1", "Second", ...files("second", MAX_ATTACHMENTS));
  expect(box().value).toBe("First");
  expect(await screen.findAllByText(/^first-\d+\.pdf$/)).toHaveLength(
    MAX_ATTACHMENTS,
  );

  fireEvent.submit(box().closest("form")!);
  await waitFor(() => expect(box().value).toBe("Second"));
  expect(await screen.findAllByText(/^second-\d+\.pdf$/)).toHaveLength(
    MAX_ATTACHMENTS,
  );
  expect(onSend).toHaveBeenCalledTimes(1);
});

it("says that it waits for room, and then that it is back", async () => {
  open("chat-1");
  refuse("chat-1", "", ...files("mine", MAX_ATTACHMENTS - 2));
  type("And the totals");
  await screen.findByText("mine-0.pdf");
  const error = new Error("No plan");
  const message = { text: "Use these", attachments: files("three", 3) };
  act(() => giveBackRefused("chat-1", message, error));
  expect(whereItIs(error)).toBe(
    "It goes back in the composer once there's room for its 3 files: a message holds 20.",
  );
  expect(box().value).toBe("And the totals");

  fireEvent.click(screen.getByRole("button", { name: "Remove mine-0.pdf" }));
  expect(box().value).toBe("Use these\n\nAnd the totals");
  expect(whereItIs(error)).toBe(
    "It's back in the composer, above what you were typing.",
  );
});

it("leaves the notice about too many files when only words come back", async () => {
  open("chat-1");
  const tooMany = Array.from(
    { length: MAX_ATTACHMENTS + 1 },
    (_, i) => new File(["x"], `mine-${i}.pdf`, { type: "application/pdf" }),
  );
  fireEvent.paste(box(), {
    clipboardData: { files: tooMany, items: [], getData: () => "" },
  });
  const notice = await screen.findByText(CAP_NOTICE);
  refuse("chat-1", "Use these prices", PRICES);
  expect(notice.isConnected).toBe(true);
});

it("goes back to its chat when the box turns to a new task, and leaves the words typed there", async () => {
  // As the expert's drawer does, which keeps its box.
  const chat = (sessionId: string | null) => (
    <ChatInput sessionId={sessionId} onSend={onSend} />
  );
  const { rerender } = render(chat("chat-1"));
  type("And the totals");
  refuse("chat-1", "Use these prices", PRICES);
  await screen.findByText("prices.pdf");

  rerender(chat(null));
  expect(box().value).toBe("And the totals");
  await waitFor(() => expect(screen.queryByText("prices.pdf")).toBeNull());

  type("");
  rerender(chat("chat-1"));
  expect(box().value).toBe("Use these prices");
  expect(await screen.findByText("prices.pdf")).toBeDefined();

  // Once sent, there is nothing to take along.
  fireEvent.submit(box().closest("form")!);
  await waitFor(() => expect(box().value).toBe(""));
  type("Use these prices");
  rerender(chat("chat-2"));
  expect(box().value).toBe("Use these prices");
});

it("keeps one for its own chat while another is open", async () => {
  const other = open("chat-2");
  refuse("chat-1", "Use these prices", PRICES);
  expect(box().value).toBe("");
  expect(screen.queryByText("prices.pdf")).toBeNull();
  other.unmount();

  open("chat-1");
  expect(box().value).toBe("Use these prices");
  expect(await screen.findByText("prices.pdf")).toBeDefined();
});

/** A box whose sends stay out until the returned call fails the last. */
function openHeld(sessionId: string) {
  let fail = () => {};
  onSend.mockImplementation(
    () =>
      new Promise<void>((_, reject) => {
        fail = () => reject(new Error("offline"));
      }),
  );
  open(sessionId);
  return () => act(async () => fail());
}

it("keeps the caret when a send from the box itself fails", async () => {
  const fail = openHeld("chat-1");
  type("Use these prices");
  fireEvent.submit(box().closest("form")!);
  await waitFor(() => expect(box().value).toBe(""));
  type("And the totals");
  box().focus();
  box().setSelectionRange(3, 3);

  await fail();
  const above = "Use these prices\n\n";
  await waitFor(() => expect(box().value).toBe(`${above}And the totals`));
  expect(box().selectionStart).toBe(above.length + 3);
});

it("holds both, in the order they were sent, when the next send fails too", async () => {
  const fail = openHeld("chat-1");
  // The second goes out while the first is on its way.
  refuse("chat-1", "Second", ...files("second", 2));
  await screen.findByText("second-0.pdf");
  fireEvent.submit(box().closest("form")!);
  await waitFor(() => expect(box().value).toBe(""));
  refuse("chat-1", "First", ...files("first", 2));
  await waitFor(() => expect(box().value).toBe("First"));
  type("First\n\nAnd the totals");

  await fail();
  await waitFor(() =>
    expect(box().value).toBe("First\n\nSecond\n\nAnd the totals"),
  );
  const chips = () =>
    screen
      .getAllByText(/^(first|second)-\d+\.pdf$/)
      .map((chip) => chip.textContent);
  await waitFor(() =>
    expect(chips()).toEqual([
      "first-0.pdf",
      "first-1.pdf",
      "second-0.pdf",
      "second-1.pdf",
    ]),
  );
});

it("waits while the next send may still need the room for its files", async () => {
  const fail = openHeld("chat-1");
  refuse("chat-1", "Second", ...files("second", MAX_ATTACHMENTS));
  await screen.findByText("second-0.pdf");
  fireEvent.submit(box().closest("form")!);
  await waitFor(() => expect(box().value).toBe(""));
  refuse("chat-1", "First", ...files("first", 1));
  expect(box().value).toBe("");

  await fail();
  await waitFor(() => expect(box().value).toBe("Second"));
  expect(await screen.findAllByText(/^second-\d+\.pdf$/)).toHaveLength(
    MAX_ATTACHMENTS,
  );
});

it("joins a file that was dropped before the box was there", async () => {
  refuse("chat-1", "Use these prices", PRICES);
  const notes = new File(["x"], "notes.pdf", { type: "application/pdf" });
  function Chat() {
    const [dropped, setDropped] = useState([notes]);
    return (
      <ChatInput
        sessionId="chat-1"
        onSend={vi.fn()}
        droppedFiles={dropped}
        onDroppedFilesConsumed={() => setDropped([])}
      />
    );
  }
  render(<Chat />);
  expect(await screen.findByText("notes.pdf")).toBeDefined();
  expect(await screen.findByText("prices.pdf")).toBeDefined();
  expect(box().value).toBe("Use these prices");
});
