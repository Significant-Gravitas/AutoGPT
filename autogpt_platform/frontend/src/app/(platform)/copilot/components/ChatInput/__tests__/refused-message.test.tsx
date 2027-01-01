import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { useState } from "react";
import { beforeEach, expect, it, vi } from "vitest";

import {
  MAX_ATTACHMENTS,
  type WorkspaceAttachment,
} from "../../../helpers/workspaceAttachments";
import { ChatInput } from "../ChatInput";

// A message the server refused waits for its own chat's box to be free.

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

it("gives back two that wait one after the other, each whole", async () => {
  open("chat-1");
  type("And the totals");
  refuse("chat-1", "First", ...files("first", MAX_ATTACHMENTS));
  refuse("chat-1", "Second", ...files("second", MAX_ATTACHMENTS));
  expect(box().value).toBe("And the totals");
  expect(screen.queryAllByText(/^first-/)).toEqual([]);

  type("");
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
  refuse("chat-1", "Use these prices");
  expect(notice.isConnected).toBe(true);
});

it("takes a box that holds only spaces for free", () => {
  open("chat-1");
  type("  ");
  refuse("chat-1", "Use these prices");
  expect(box().value).toBe("Use these prices");
});

it("keeps one for its own chat while another is open", async () => {
  const first = open("chat-1");
  type("And the totals");
  refuse("chat-1", "Use these prices", PRICES);
  first.unmount();

  const other = open("chat-2");
  expect(box().value).toBe("");
  expect(screen.queryByText("prices.pdf")).toBeNull();
  other.unmount();

  open("chat-1");
  expect(box().value).toBe("Use these prices");
  expect(await screen.findByText("prices.pdf")).toBeDefined();
});

it("isn't mixed with a file attached in the meantime", async () => {
  open("chat-1");
  const notes = new File(["x"], "notes.pdf", { type: "application/pdf" });
  fireEvent.paste(box(), {
    clipboardData: { files: [notes], items: [], getData: () => "" },
  });
  await screen.findByText("notes.pdf");
  refuse("chat-1", "Use these prices", PRICES);
  expect(box().value).toBe("");
  expect(screen.queryByText("prices.pdf")).toBeNull();

  fireEvent.click(screen.getByRole("button", { name: "Remove notes.pdf" }));
  expect(await screen.findByText("prices.pdf")).toBeDefined();
  expect(box().value).toBe("Use these prices");
});

it("waits for a file that was dropped before the box was there", async () => {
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
  expect(box().value).toBe("");

  fireEvent.click(screen.getByRole("button", { name: "Remove notes.pdf" }));
  expect(await screen.findByText("prices.pdf")).toBeDefined();
  expect(box().value).toBe("Use these prices");
});
