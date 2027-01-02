import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { useState } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  MAX_ATTACHMENTS,
  MAX_FOLDER_ATTACHMENTS,
  type WorkspaceAttachment,
} from "../../../helpers/workspaceAttachments";
import {
  returnMessage,
  useReturnedMessagesStore,
  whereItIs,
} from "../../../returnedMessages";
import { ChatErrorBanner } from "../../ChatMessagesContainer/components/ChatErrorBanner/ChatErrorBanner";
import {
  readMentionEditor,
  selectionOf,
} from "../../CredentialMention/editorHelpers";
import { serializeCredentialMention } from "../../CredentialMention/helpers";
import { ChatInput } from "../ChatInput";

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: vi.fn(),
  useToast: () => ({ toast: vi.fn(), dismiss: vi.fn() }),
}));

// A message that didn't go out comes back to its own chat's box, above what was
// typed since, without getting in the way of the typing. Its chat's store holds
// it until it is sent again or taken out.

const PRICES = file("prices");
const NOTES = new File(["x"], "notes.pdf", { type: "application/pdf" });

function file(name: string) {
  return {
    kind: "workspace" as const,
    fileId: name,
    name: `${name}.pdf`,
    mimeType: "application/pdf",
  };
}

function files(name: string, count: number) {
  return Array.from({ length: count }, (_, i) => file(`${name}-${i}`));
}

function folders(name: string, count: number) {
  return Array.from({ length: count }, (_, i) => ({
    kind: "folder" as const,
    folderId: `${name}-${i}`,
    name: `${name}-${i}`,
    fileCount: 1,
    subfolderCount: 0,
  }));
}

const onSend = vi.fn();

beforeEach(() => {
  onSend.mockReset();
  useReturnedMessagesStore.setState({ messages: {} });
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

function attach(...added: File[]) {
  fireEvent.paste(box(), {
    clipboardData: { files: added, items: [], getData: () => "" },
  });
}

function send() {
  fireEvent.submit(box().closest("form")!);
}

function refuse(
  chat: string,
  text: string,
  attachments: WorkspaceAttachment[] = [],
  more: { order?: number; error?: Error } = {},
) {
  act(() => void returnMessage(chat, { text, attachments, ...more }));
}

/** The files and folders in the box, by the buttons that take them out. */
function inBox() {
  return screen
    .queryAllByRole("button", { name: /^Remove / })
    .map((button) =>
      button
        .getAttribute("aria-label")!
        .replace(/^Remove (folder )?|\.pdf$/g, ""),
    );
}

const boxHolds = (...names: string[]) =>
  waitFor(() => expect(inBox()).toEqual(names));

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

it("goes above the words typed since, with its file, and the caret stays in them", async () => {
  open("chat-1");
  type("And the totals");
  box().focus();
  box().setSelectionRange(3, 7);
  refuse("chat-1", "Use these prices", [PRICES]);

  const above = "Use these prices\n\n";
  expect(box().value).toBe(`${above}And the totals`);
  await boxHolds("prices");
  expect(box().selectionStart).toBe(above.length + 3);
  expect(box().selectionEnd).toBe(above.length + 7);

  await expectTypingKept(box(), " new", above.length + 3);
  expect(box().value).toBe(`${above}And new the totals`);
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

describe("while a word is being composed", () => {
  function compose(typed: string, part: string) {
    box().focus();
    fireEvent.compositionStart(box());
    type(`${typed}${part}`);
  }

  it.each([
    ["another message", "And ", false],
    ["nothing yet", "", false],
    ["another message, with sending off", "And ", true],
  ])("waits for it to end, after %s", (_, typed, sendDisabled) => {
    render(
      <ChatInput
        sessionId="chat-1"
        onSend={onSend}
        sendDisabled={sendDisabled}
      />,
    );
    type(typed);
    compose(typed, "にほ");
    refuse("chat-1", "Use these prices");
    expect(box().value).toBe(`${typed}にほ`);
    type(`${typed}日本`);
    expect(box().value).toBe(`${typed}日本`);

    fireEvent.compositionEnd(box());
    expect(box().value).toBe(`Use these prices\n\n${typed}日本`);
    expect(box().selectionStart).toBe(box().value.length);
  });

  it("leaves it to its chat when that is left meanwhile", () => {
    const chat = (sessionId: string) => (
      <ChatInput sessionId={sessionId} onSend={onSend} />
    );
    const { rerender, unmount } = render(chat("chat-1"));
    compose("", "にほ");
    refuse("chat-1", "First");
    rerender(chat("chat-2"));
    fireEvent.compositionEnd(box());
    expect(box().value).toBe("にほ");

    type("");
    rerender(chat("chat-1"));
    expect(box().value).toBe("First");
    type("");
    compose("", "にほ");
    refuse("chat-1", "Second");
    unmount();
    open("chat-1");
    expect(box().value).toBe("Second");
  });

  it("takes two after one that is there already, in their order", () => {
    open("chat-1");
    refuse("chat-1", "First");
    type("First\n\nAnd ");
    compose("First\n\nAnd ", "にほ");
    refuse("chat-1", "Second");
    refuse("chat-1", "Third");
    fireEvent.compositionEnd(box());
    expect(box().value).toBe("First\n\nSecond\n\nThird\n\nAnd にほ");
  });
});

describe("the order they were sent in", () => {
  it("holds for two that came while the chat was closed", async () => {
    refuse("chat-1", "First", files("first", 1));
    refuse("chat-1", "Second", files("second", 1));
    open("chat-1");
    expect(box().value).toBe("First\n\nSecond");
    await boxHolds("first-0", "second-0");
  });

  it("holds when the later one comes back first", async () => {
    open("chat-1");
    type("And the totals");
    refuse("chat-1", "Second", files("second", 1), { order: 2 });
    refuse("chat-1", "First", files("first", 1), { order: 1 });
    expect(box().value).toBe("First\n\nSecond\n\nAnd the totals");
    await boxHolds("first-0", "second-0");
  });

  it("holds when the next send fails too", async () => {
    const fail = openHeld("chat-1");
    // The second goes out while the first is on its way.
    type("Second");
    attach(NOTES);
    await boxHolds("notes");
    send();
    await waitFor(() => expect(box().value).toBe(""));
    refuse("chat-1", "First", files("first", 2), { order: 0 });
    await waitFor(() => expect(box().value).toBe("First"));
    type("First\n\nAnd the totals");

    await fail();
    await waitFor(() =>
      expect(box().value).toBe("First\n\nSecond\n\nAnd the totals"),
    );
    await boxHolds("first-0", "first-1", "notes");
  });

  it("holds after the box has turned away and back", async () => {
    const chat = (sessionId: string | null) => (
      <ChatInput sessionId={sessionId} onSend={onSend} />
    );
    const { rerender } = render(chat("chat-1"));
    refuse("chat-1", "First", files("first", MAX_ATTACHMENTS));
    refuse("chat-1", "Second", files("second", 1));
    expect(box().value).toBe("First");

    rerender(chat(null));
    expect(box().value).toBe("");
    rerender(chat("chat-1"));
    expect(box().value).toBe("First");
    send();
    await waitFor(() => expect(box().value).toBe("Second"));
    await boxHolds("second-0");
  });
});

describe("its own chat", () => {
  it("keeps it while another is open", async () => {
    const other = open("chat-2");
    refuse("chat-1", "Use these prices", [PRICES]);
    expect(box().value).toBe("");
    expect(inBox()).toEqual([]);
    other.unmount();

    open("chat-1");
    expect(box().value).toBe("Use these prices");
    await boxHolds("prices");
  });

  it("keeps its files when the chat is left with words typed, and opened again", async () => {
    useAuthStore.setState({ user: { id: "sam" } as User });
    const chat = (
      <ChatInput sessionId="chat-1" draftKey="session:chat-1" onSend={onSend} />
    );
    const { unmount } = render(chat);
    type("And the totals");
    refuse("chat-1", "Use these prices", [PRICES]);
    await boxHolds("prices");
    unmount();

    render(chat);
    expect(box().value).toBe("Use these prices\n\nAnd the totals");
    await boxHolds("prices");
  });

  it("takes it along when the box turns to another, and leaves the words typed there", async () => {
    // As the expert's drawer does, which keeps its box.
    const chat = (sessionId: string | null) => (
      <ChatInput sessionId={sessionId} onSend={onSend} />
    );
    const { rerender } = render(chat("chat-1"));
    type("And the totals");
    refuse("chat-1", "Use these prices", [PRICES]);
    refuse("chat-2", "Call them", files("list", 1));
    await boxHolds("prices");

    rerender(chat("chat-2"));
    expect(box().value).toBe("Call them\n\nAnd the totals");
    await boxHolds("list-0");

    rerender(chat(null));
    expect(box().value).toBe("And the totals");
    await boxHolds();
    type("");
    rerender(chat("chat-1"));
    expect(box().value).toBe("Use these prices");
    await boxHolds("prices");
  });

  it("is the one that began with it", async () => {
    // As in the expert's drawer, whose box stays as the chat begins.
    let fail = () => {};
    onSend.mockImplementation(
      () =>
        new Promise<void>((_, reject) => {
          fail = () => reject(new Error("offline"));
        }),
    );
    const chat = (sessionId: string | null) => (
      <ChatInput sessionId={sessionId} onSend={onSend} />
    );
    const { rerender } = render(chat(null));
    refuse("chat-input", "Before");
    expect(box().value).toBe("Before");
    rerender(chat("chat-1"));
    expect(box().value).toBe("Before");

    rerender(chat(null));
    type("Use these prices");
    attach(NOTES);
    await boxHolds("notes");
    send();
    await waitFor(() => expect(box().value).toBe(""));
    rerender(chat("chat-2"));
    await act(async () => fail());
    await waitFor(() => expect(box().value).toBe("Use these prices"));
    await boxHolds("notes");
  });

  it("has nothing left of it once it is sent", async () => {
    open("chat-1");
    refuse("chat-1", "Use these prices", [PRICES]);
    await boxHolds("prices");
    send();
    await waitFor(() => expect(box().value).toBe(""));
    expect(onSend).toHaveBeenCalledWith("Use these prices", undefined, [
      PRICES,
    ]);
    expect(useReturnedMessagesStore.getState().messages).toEqual({});
  });

  it("has nothing left of it once it is taken out", async () => {
    open("chat-1");
    refuse("chat-1", "Use these prices", [PRICES]);
    await boxHolds("prices");
    fireEvent.click(screen.getByRole("button", { name: "Remove prices.pdf" }));
    type("");
    await boxHolds();
    expect(useReturnedMessagesStore.getState().messages).toEqual({});
  });
});

it("goes to its own box when two are on the page", () => {
  render(
    <>
      <ChatInput inputId="one" sessionId="chat-1" onSend={onSend} />
      <ChatInput inputId="two" draftKey="new:chat" onSend={onSend} />
    </>,
  );
  refuse("chat-1", "First");
  // A box whose chat hasn't begun is named by its id.
  refuse("two", "Second");
  const values = screen
    .getAllByLabelText<HTMLTextAreaElement>("Chat message input")
    .map((field) => field.value);
  expect(values).toEqual(["First", "Second"]);
});

describe("room for its files", () => {
  const error = new Error("No plan");
  function openWithBanner() {
    render(
      <>
        <ChatErrorBanner error={error} />
        <ChatInput sessionId="chat-1" onSend={onSend} />
      </>,
    );
  }
  const banner = () => screen.getByTestId("chat-error-banner").textContent;

  it.each([
    {
      limit: "files",
      held: files("mine", MAX_ATTACHMENTS - 2),
      message: files("three", 3),
      waits: `It goes back in the composer once there's room for its 3 files: a message holds ${MAX_ATTACHMENTS}.`,
      takenOut: "Remove mine-0.pdf",
    },
    {
      limit: "folders",
      held: folders("mine", MAX_FOLDER_ATTACHMENTS),
      message: folders("more", 1),
      waits: `It goes back in the composer once there's room for its folder: a message holds ${MAX_FOLDER_ATTACHMENTS}.`,
      takenOut: "Remove folder mine-0",
    },
  ])("says that it waits for $limit, and then that it is back", async (one) => {
    openWithBanner();
    refuse("chat-1", "", one.held);
    type("And the totals");
    refuse("chat-1", "Use these", one.message, { error });
    expect(banner()).toContain(one.waits);
    expect(box().value).toBe("And the totals");
    expect(inBox()).not.toContain("more-0");

    fireEvent.click(screen.getByRole("button", { name: one.takenOut }));
    expect(box().value).toBe("Use these\n\nAnd the totals");
    expect(banner()).toContain(
      "It's back in the composer, above what you were typing.",
    );
    await waitFor(() =>
      expect(inBox()).toHaveLength(one.held.length - 1 + one.message.length),
    );
  });

  it.each([
    [files("a", 1), "file is", "file: a message holds 20"],
    [files("a", 2), "files are", "2 files: a message holds 20"],
    [folders("a", 1), "folder is", "folder: a message holds 20 attachments"],
    [
      folders("a", 2),
      "folders are",
      "2 folders: a message holds 20 attachments",
    ],
    [
      [...files("a", 2), ...folders("b", 1)],
      "attachments are",
      "3 attachments: a message holds 20",
    ],
  ])("names what it carries: %#", (attachments, back, waits) => {
    const message = { text: "", attachments, order: 1 };
    expect(whereItIs({ ...message, place: "alone" }, "It")).toBe(
      `Its ${back} back in the composer`,
    );
    expect(whereItIs({ ...message, place: "needs-files-room" }, "It")).toBe(
      `It goes back in the composer once there's room for its ${waits}`,
    );
  });

  it("isn't kept from a small one by a big one sent before", async () => {
    openWithBanner();
    refuse("chat-1", "", files("mine", 1));
    refuse("chat-1", "Big", files("big", MAX_ATTACHMENTS));
    refuse("chat-1", "Small", files("small", 1), { error });
    expect(banner()).toContain("It's back in the composer.");
    expect(box().value).toBe("Small");
    await boxHolds("mine-0", "small-0");
  });

  it("is kept for the next send, as long as that may fail", async () => {
    const fail = openHeld("chat-1");
    refuse("chat-1", "Second", files("second", MAX_ATTACHMENTS));
    await waitFor(() => expect(inBox()).toHaveLength(MAX_ATTACHMENTS));
    send();
    await waitFor(() => expect(box().value).toBe(""));
    refuse("chat-1", "First", files("first", 1), { order: 0 });
    expect(box().value).toBe("");

    await fail();
    await waitFor(() => expect(box().value).toBe("First"));
    await boxHolds("first-0");
  });

  it("is left to a file that was dropped before the box was there", async () => {
    refuse("chat-1", "Use these prices", files("big", MAX_ATTACHMENTS));
    function Chat() {
      const [dropped, setDropped] = useState([NOTES]);
      return (
        <ChatInput
          sessionId="chat-1"
          onSend={onSend}
          droppedFiles={dropped}
          onDroppedFilesConsumed={() => setDropped([])}
        />
      );
    }
    render(<Chat />);
    await boxHolds("notes");
    expect(box().value).toBe("");
  });

  it("doesn't touch the notice about too many files", async () => {
    open("chat-1");
    attach(
      ...Array.from(
        { length: MAX_ATTACHMENTS + 1 },
        (_, i) => new File(["x"], `mine-${i}.pdf`, { type: "application/pdf" }),
      ),
    );
    const notice = await screen.findByText(
      `Up to ${MAX_ATTACHMENTS} attachments per message — 1 not added`,
    );
    refuse("chat-1", "Use these prices");
    expect(notice.isConnected).toBe(true);
  });
});

it("keeps the caret when a send from the box itself fails, and says where the message is", async () => {
  const fail = openHeld("chat-1");
  type("Use these prices");
  send();
  await waitFor(() => expect(box().value).toBe(""));
  type("And the totals");
  box().focus();
  box().setSelectionRange(3, 3);

  await fail();
  const above = "Use these prices\n\n";
  await waitFor(() => expect(box().value).toBe(`${above}And the totals`));
  expect(box().selectionStart).toBe(above.length + 3);
  expect(toast).toHaveBeenCalledWith(
    expect.objectContaining({
      description:
        "offline — your message is back in the composer, above what you were typing.",
    }),
  );
});
