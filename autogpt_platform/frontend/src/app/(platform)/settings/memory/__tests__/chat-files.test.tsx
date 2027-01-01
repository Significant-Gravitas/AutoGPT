import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, expect, it, onTestFinished, vi } from "vitest";

import { servePlan } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { server } from "@/mocks/mock-server";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { MemoryChatPanel } from "../components/MemoryChatPanel/MemoryChatPanel";
import { renderMemoryPage, setupMemoryChat } from "./chat-test-helpers";

vi.mock("@/lib/auth/actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token" }),
}));

// A file attached in the memory chat goes out with its message, or stays in the
// box.

const PRICES = new File(["x"], "prices.pdf", { type: "application/pdf" });
const turns: Record<string, unknown>[] = [];

beforeEach(() => {
  turns.length = 0;
  setupMemoryChat();
  server.use(
    http.post("*/api/chat/sessions/:sessionId/stream", async ({ request }) => {
      turns.push((await request.clone().json()) as Record<string, unknown>);
      return streamSseResponse(
        assistantTextChunks(`Answer ${turns.length}.`, {
          messageId: `answer-${turns.length}`,
        }),
        { abortSignal: request.signal },
      );
    }),
  );
});

async function attachAndSend() {
  const user = userEvent.setup();
  renderMemoryPage();
  await user.click(
    await screen.findByRole("button", { name: "View my summary" }),
  );
  const panel = within(
    await screen.findByRole("complementary", { name: "Memory chat panel" }),
  );
  await panel.findByText("Answer 1.");
  const box = panel.getByLabelText<HTMLTextAreaElement>("Chat message input");
  // Off until the answer has ended, as a pasted file is.
  await waitFor(() =>
    expect(
      panel.getByRole("button", { name: "Add files and more" }),
    ).toHaveProperty("disabled", false),
  );

  fireEvent.paste(box, {
    clipboardData: { files: [PRICES], items: [], getData: () => "" },
  });
  await panel.findByText("prices.pdf");
  await user.type(box, "Remember these{Enter}");
  return { panel, box };
}

it("sends the file with the message", async () => {
  server.use(
    http.post("*/api/workspace/files/upload", () =>
      HttpResponse.json({
        file_id: "file-1",
        name: "prices.pdf",
        path: "/prices.pdf",
        mime_type: "application/pdf",
        size_bytes: 1,
      }),
    ),
  );
  const { panel } = await attachAndSend();

  expect(await panel.findByText("Answer 2.")).toBeDefined();
  expect(turns[1]).toMatchObject({
    message: "Remember these",
    file_ids: ["file-1"],
  });
});

it("keeps the message and the file when it can't be uploaded", async () => {
  server.use(
    http.post("*/api/workspace/files/upload", () =>
      HttpResponse.json({ detail: "The file is too large" }, { status: 413 }),
    ),
  );
  const { panel, box } = await attachAndSend();

  await waitFor(() => expect(box.value).toBe("Remember these"));
  expect(panel.getByText("prices.pdf")).toBeDefined();
  expect(
    (await screen.findAllByText(/The file is too large/)).length,
  ).toBeGreaterThan(0);
  expect(turns).toHaveLength(1);
});

it("says why it takes no file without a plan, in a chat that goes on", async () => {
  openCompany();
  onTestFinished(leaveCompany);
  servePlan("canceled", { hasOwnConnection: true });
  render(
    <MemoryChatPanel
      scopeName="Otto"
      isOpen
      isStarting={false}
      startError={false}
      sessionId="memory-chat"
      organizationId="org-acme"
      messages={[]}
      status="ready"
      error={undefined}
      queuedMessages={[]}
      isTurnSettling={false}
      onSend={vi.fn()}
      onBackendTurn={vi.fn()}
      onStop={vi.fn()}
      onRetry={vi.fn()}
      onClose={vi.fn()}
    />,
  );

  await userEvent.click(
    await screen.findByRole("button", { name: "Add files and more" }),
  );
  expect(
    (
      await screen.findAllByText(
        "Files can be added again when Acme has a plan",
      )
    ).length,
  ).toBeGreaterThan(0);
});
