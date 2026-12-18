import { server } from "@/mocks/mock-server";
import {
  cleanup,
  fireEvent,
  render,
  screen,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { afterEach, describe, expect, it, vi } from "vitest";
import output from "../../../DesignPage/__tests__/pageOutput.json";
import { APPLY_MESSAGE, DISCARD_MESSAGE } from "../../../DesignPage/helpers";
import { CopilotChatActionsProvider } from "../../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { useCopilotUIStore } from "../../../../store";
import type { CopilotChatSurface } from "../../../CopilotChatActionsProvider/useCopilotChatActions";
import type { MessagePart } from "../../helpers";
import { ChainMessageParts } from "../ChainMessageParts";

vi.mock("../../../ToolChain/ToolChain", () => ({
  ToolChain: () => <div data-testid="tool-chain" />,
}));

function pagePart(overrides: Record<string, unknown> = {}) {
  return {
    type: "tool-design_page",
    toolCallId: "call-1",
    state: "output-available",
    input: {},
    output,
    ...overrides,
  } as unknown as MessagePart;
}

function renderParts(
  parts: MessagePart[],
  canActOnCards = true,
  chatSurface: CopilotChatSurface = "copilot",
) {
  const onSend = vi.fn();
  render(
    <CopilotChatActionsProvider onSend={onSend} chatSurface={chatSurface}>
      <ChainMessageParts
        parts={parts}
        messageID="message-1"
        isCurrentlyStreaming={false}
        isLatestAnswer
        canActOnCards={canActOnCards}
      />
    </CopilotChatActionsProvider>,
  );
  return { onSend };
}

describe("page preview card", () => {
  afterEach(cleanup);

  it("draws the page the backend resolved, outside the tool chain", () => {
    renderParts([pagePart()]);

    expect(screen.getByText("Page preview")).toBeDefined();
    expect(screen.getByText("Posts")).toBeDefined();
    expect(screen.getByText("Pick a keyword to draft.")).toBeDefined();
    expect(screen.getByText("remote work")).toBeDefined();
    expect(screen.queryByTestId("tool-chain")).toBeNull();
    // A preview runs nothing, so its row buttons stay off the table.
    expect(screen.queryByRole("button", { name: /^Draft/ })).toBeNull();
  });

  it.each([
    ["Apply", APPLY_MESSAGE],
    ["Discard", DISCARD_MESSAGE],
  ])("sends %s as the user's reply, once", (label, message) => {
    const { onSend } = renderParts([pagePart()]);

    fireEvent.click(screen.getByRole("button", { name: label }));
    fireEvent.click(screen.getByRole("button", { name: label }));

    expect(onSend).toHaveBeenCalledTimes(1);
    expect(onSend).toHaveBeenCalledWith(message);
  });

  it("shows a saved page as a card that opens it in the panel, with no buttons", () => {
    const page = { ...output.page, id: "page-1", revision: 1 };
    server.use(
      http.get("*/api/pages", () =>
        HttpResponse.json({ pages: [listed("page-1", 1)] }),
      ),
    );
    useCopilotUIStore.getState().closeArtifactPanel();
    renderParts([pagePart({ output: { ...output, saved: true, page } })]);

    expect(screen.getByText("Page saved")).toBeDefined();
    // The page itself is in the card; drawing it here too showed it twice.
    expect(screen.queryByText("Pick a keyword to draft.")).toBeNull();
    expect(screen.queryByRole("button", { name: "Apply" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Posts Page" }));
    expect(
      useCopilotUIStore.getState().artifactPanel.activeArtifact,
    ).toMatchObject({ id: "page-1", page: true });
  });

  it("says when a long table was shortened, and where every row is", () => {
    renderParts([pagePart({ output: { ...output, clipped: true } })]);

    expect(
      screen.getByText(
        "Long tables are shortened in this card. Apply it to see every row on the page.",
      ),
    ).toBeDefined();
  });

  it("draws a saved page in a shared chat, whose viewer can't open it", () => {
    const page = { ...output.page, id: "page-1", revision: 1 };
    const reply = {
      type: "text",
      text: "See [Competitors](/pages/7c1d2e3f-4a5b-4c6d-8e9f-0a1b2c3d4e5f).",
    } as unknown as MessagePart;
    renderParts(
      [
        pagePart({ output: { ...output, saved: true, clipped: true, page } }),
        reply,
      ],
      true,
      "share",
    );

    expect(screen.getByText("Page saved")).toBeDefined();
    expect(screen.getByText("Pick a keyword to draft.")).toBeDefined();
    expect(
      screen.getByText("Long tables are shortened in this card."),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Posts Page" })).toBeNull();
    expect(screen.queryByRole("link", { name: "Open it in Pages" })).toBeNull();
    expect(screen.getByText("See Competitors.")).toBeDefined();
    expect(screen.queryByRole("link", { name: "Competitors" })).toBeNull();
  });

  it("refuses to apply a preview of a page that has moved on", async () => {
    const page = { ...output.page, id: "page-1", revision: 2 };
    server.use(
      http.get("*/api/pages", () =>
        HttpResponse.json({ pages: [listed("page-1", 3)] }),
      ),
    );
    renderParts([pagePart({ output: { ...output, page } })]);

    expect(
      await screen.findByText(/A newer version of this page exists/),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Apply" })).toBeNull();
  });

  it("refuses to apply a new page's preview once its chat saved one", async () => {
    server.use(
      http.get("*/api/pages", () =>
        HttpResponse.json({
          pages: [{ ...listed("page-9", 1), chat_session_id: "chat-1" }],
        }),
      ),
    );
    renderParts([pagePart({ output: { ...output, session_id: "chat-1" } })]);

    expect(
      await screen.findByText(/A newer version of this page exists/),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Apply" })).toBeNull();
  });
});

function listed(id: string, revision: number) {
  return {
    id,
    title: "Posts",
    revision,
    workflow_count: 2,
    expert_count: 0,
    updated_at: "2026-11-21T12:00:00Z",
  };
}
