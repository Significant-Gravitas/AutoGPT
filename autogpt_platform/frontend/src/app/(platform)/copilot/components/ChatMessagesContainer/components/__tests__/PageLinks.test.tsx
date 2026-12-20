import type { ResolvedPage } from "@/app/api/__generated__/models/resolvedPage";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import type { UIDataTypes, UIMessage, UITools } from "ai";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useCopilotUIStore } from "../../../../store";
import { ArtifactPanel } from "../../../ArtifactPanel/ArtifactPanel";
import { CopilotChatActionsProvider } from "../../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { MessagePartRenderer } from "../MessagePartRenderer";

type Part = UIMessage<unknown, UIDataTypes, UITools>["parts"][number];

const flags = vi.hoisted(() => ({ pages: true }));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/services/feature-flags/use-get-flag")
  >()),
  useGetFlag: (flag: string) => flag === "pages" && flags.pages,
}));

const PAGE_ID = "7c1d2e3f-4a5b-4c6d-8e9f-0a1b2c3d4e5f";
const OTHER_PAGE_ID = "9e8d7c6b-5a4f-4e3d-8c2b-1a0f9e8d7c6b";

function page(): ResolvedPage {
  return {
    id: PAGE_ID,
    title: "Competitors",
    revision: 2,
    pinned_library_agent_id: null,
    chat_session_id: "chat-1",
    has_previous: false,
    sections: [
      {
        kind: "expert_learned",
        index: 0,
        expert_id: "nadia",
        expert_name: "Nadia",
        facts: [{ fact: "Acme cut its prices by 10%.", created_at: null }],
      },
    ],
  } as ResolvedPage;
}

function renderReply(text: string, readOnly = false) {
  const part = { type: "text", text } as Part;
  render(
    <>
      <MessagePartRenderer
        part={part}
        messageID="m1"
        partIndex={0}
        readOnly={readOnly}
      />
      <ArtifactPanel />
    </>,
  );
}

function openedArtifact() {
  return useCopilotUIStore.getState().artifactPanel.activeArtifact;
}

describe("a link to one of the user's pages in Otto's reply", () => {
  beforeEach(() => {
    flags.pages = true;
    useCopilotUIStore.getState().closeArtifactPanel();
    server.use(
      http.get(`*/api/pages/${PAGE_ID}`, () => HttpResponse.json(page())),
      http.get(`*/api/pages/${OTHER_PAGE_ID}`, () =>
        HttpResponse.json({ detail: "Not found" }, { status: 404 }),
      ),
    );
  });

  afterEach(cleanup);

  it("gets a card that opens the page, read-only, in the side panel", async () => {
    renderReply(`Your page is ready: [Competitors](/pages/${PAGE_ID}).`);

    fireEvent.click(
      await screen.findByRole("button", { name: "Competitors Page" }),
    );

    expect(openedArtifact()).toMatchObject({ id: PAGE_ID, page: true });
    const shown = await screen.findByRole("article", { name: "Competitors" });
    expect(
      within(shown).getByText("Acme cut its prices by 10%."),
    ).toBeDefined();
    const open = within(shown).getByRole("link", { name: "Open in Pages" });
    expect(open.getAttribute("href")).toBe(`/pages/${PAGE_ID}`);
    expect(screen.queryByRole("button", { name: "Download" })).toBeNull();
  });

  it("opens the panel from the link in the text, and goes to Pages on a modified click", async () => {
    renderReply(`See [your page](/pages/${PAGE_ID}).`);

    const link = await screen.findByRole("link", { name: "your page" });
    expect(link.getAttribute("href")).toBe(`/pages/${PAGE_ID}`);
    expect(fireEvent.click(link, { metaKey: true })).toBe(true);
    expect(openedArtifact()).toBeNull();

    expect(fireEvent.click(link)).toBe(false);
    expect(openedArtifact()).toMatchObject({ id: PAGE_ID, page: true });
    expect(
      await screen.findByRole("article", { name: "Competitors" }),
    ).toBeDefined();
  });

  it("cards a bare link to this app's own page address too", async () => {
    renderReply(`It's at ${window.location.origin}/pages/${PAGE_ID}`);

    expect(
      await screen.findByRole("button", { name: "Page Page" }),
    ).toBeDefined();
  });

  it("says a page the user can't read isn't available, as for a missing file", async () => {
    renderReply(`[Old page](/pages/${OTHER_PAGE_ID})`);

    fireEvent.click(
      await screen.findByRole("button", { name: "Old page Page" }),
    );

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("This page isn't available.");
    expect(screen.queryByRole("article")).toBeNull();
  });

  it.each([
    ["the Pages flag is off", false, false],
    ["the chat is read-only", true, true],
  ])("leaves the link a plain link when %s", async (_, pagesOn, readOnly) => {
    flags.pages = pagesOn;
    renderReply(`[Competitors](/pages/${PAGE_ID})`, readOnly);

    expect(await screen.findByText("Competitors")).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Competitors Page" }),
    ).toBeNull();
    expect(openedArtifact()).toBeNull();
  });

  it("shows a page link in a shared chat as its text, with no card", async () => {
    const text = `See [Competitors](/pages/${PAGE_ID}).`;
    render(
      <CopilotChatActionsProvider onSend={vi.fn()} chatSurface="share">
        <MessagePartRenderer
          part={{ type: "text", text } as Part}
          messageID="m1"
          partIndex={0}
        />
      </CopilotChatActionsProvider>,
    );

    expect(await screen.findByText("See Competitors.")).toBeDefined();
    expect(screen.queryByRole("link", { name: "Competitors" })).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Competitors Page" }),
    ).toBeNull();
  });

  it("ignores a link to another site's /pages path and a partial page id", async () => {
    renderReply(
      `[Elsewhere](https://example.com/pages/${PAGE_ID}) [Half](/pages/${PAGE_ID.slice(0, 13)})`,
    );

    expect(await screen.findByText("Elsewhere")).toBeDefined();
    expect(screen.queryByRole("button", { name: /Page$/ })).toBeNull();
  });
});
