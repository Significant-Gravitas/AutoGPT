import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import {
  act,
  fireEvent,
  render,
  screen,
} from "@/tests/integrations/test-utils";
import { afterEach, expect, it, vi } from "vitest";

import { ChatInput } from "../ChatInput";

// A message the server refused waits for its own chat's box to be free.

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

it("gives back two that wait in the order they were sent", async () => {
  open("chat-1");
  type("And the totals");
  refuse("chat-1", "First", PRICES);
  refuse("chat-1", "Second", TOTALS);
  expect(box().value).toBe("And the totals");
  expect(screen.queryByText("prices.pdf")).toBeNull();

  type("");
  expect(box().value).toBe("First\n\nSecond");
  const names = await screen.findAllByText(/^(prices|totals)\.pdf$/);
  expect(names.map((name) => name.textContent)).toEqual([
    "prices.pdf",
    "totals.pdf",
  ]);
});

it("keeps one for its own chat while another is open", async () => {
  const first = open("chat-1");
  type("And the totals");
  refuse("chat-1", "Use these prices");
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
  refuse("chat-1", "Use these prices");
  expect(box().value).toBe("");
  expect(screen.queryByText("prices.pdf")).toBeNull();

  fireEvent.click(screen.getByRole("button", { name: "Remove notes.pdf" }));
  expect(await screen.findByText("prices.pdf")).toBeDefined();
  expect(box().value).toBe("Use these prices");
});
