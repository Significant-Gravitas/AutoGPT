import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { afterEach, expect, it, vi } from "vitest";

import {
  readMentionEditor,
  selectionOf,
} from "../../CredentialMention/editorHelpers";
import { serializeCredentialMention } from "../../CredentialMention/helpers";
import { ChatInput } from "../ChatInput";

// A message that didn't go out comes back to its own chat's box, above what was
// typed since, without getting in the way of the typing.

const PRICES = file("file-1", "prices.pdf");
const TOTALS = file("file-2", "totals.pdf");

function file(fileId: string, name: string) {
  return {
    kind: "workspace" as const,
    fileId,
    name,
    mimeType: "application/pdf",
  };
}

afterEach(() => useCopilotUIStore.setState({ refusedMessages: {} }));

function open(sessionId: string) {
  return render(
    <ChatInput key={sessionId} sessionId={sessionId} onSend={vi.fn()} />,
  );
}

function box() {
  return screen.getByLabelText<HTMLTextAreaElement>("Chat message input");
}

function type(value: string) {
  fireEvent.change(box(), { target: { value } });
}

function refuse(sessionId: string, text: string, attachment = PRICES) {
  act(() =>
    useCopilotUIStore
      .getState()
      .giveBackRefused(sessionId, { text, attachments: [attachment] }),
  );
}

it("goes above the words typed since, with its file, and the caret stays in them", async () => {
  open("chat-1");
  type("And the totals");
  box().focus();
  box().setSelectionRange(3, 7);
  refuse("chat-1", "Use these prices");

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
  refuse("chat-1", "Use these prices");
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
  refuse("chat-1", "Use these prices");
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
  refuse("chat-1", "");
  expect(await screen.findByText("prices.pdf")).toBeDefined();
  expect(screen.getByText("notes.pdf")).toBeDefined();
});

it("gives back two that came while the chat was closed, in their order", async () => {
  refuse("chat-1", "First", PRICES);
  refuse("chat-1", "Second", TOTALS);
  open("chat-1");
  expect(box().value).toBe("First\n\nSecond");
  const names = await screen.findAllByText(/^(prices|totals)\.pdf$/);
  expect(names.map((name) => name.textContent)).toEqual([
    "prices.pdf",
    "totals.pdf",
  ]);
});

it("keeps one for its own chat while another is open", async () => {
  const other = open("chat-2");
  refuse("chat-1", "Use these prices");
  expect(box().value).toBe("");
  expect(screen.queryByText("prices.pdf")).toBeNull();
  other.unmount();

  open("chat-1");
  expect(box().value).toBe("Use these prices");
  expect(await screen.findByText("prices.pdf")).toBeDefined();
});

it("keeps the caret when a send from the box itself fails", async () => {
  let fail = () => {};
  const onSend = () =>
    new Promise<void>((_, reject) => {
      fail = () => reject(new Error("offline"));
    });
  render(<ChatInput onSend={onSend} />);
  type("Use these prices");
  fireEvent.submit(box().closest("form")!);
  await waitFor(() => expect(box().value).toBe(""));
  type("And the totals");
  box().focus();
  box().setSelectionRange(3, 3);

  await act(async () => fail());
  const above = "Use these prices\n\n";
  await waitFor(() => expect(box().value).toBe(`${above}And the totals`));
  expect(box().selectionStart).toBe(above.length + 3);
});
