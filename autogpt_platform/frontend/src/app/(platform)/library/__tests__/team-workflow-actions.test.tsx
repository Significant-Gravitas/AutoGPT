import userEvent from "@testing-library/user-event";
import { delay, http, HttpResponse } from "msw";
import { expect, test } from "vitest";
import {
  getGetV2GetFolderTreeMockHandler,
  getGetV2ListLibraryFoldersMockHandler,
} from "@/app/api/__generated__/endpoints/folders/folders.msw";
import { getGetV1ListAllExecutionsMockHandler } from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import {
  getGetV2ListFavoriteLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";
import LibraryPage from "../page";

const PAGE = { total_pages: 1, current_page: 1, page_size: 20 };

function serveWorkflow(
  overrides: Partial<LibraryAgent>,
  beforeAnswer: () => Promise<unknown> = async () => undefined,
) {
  const workflow: LibraryAgent = {
    ...getGetV2ListLibraryAgentsResponseMock().agents[0],
    id: "lib-billing",
    name: "Billing run",
    folder_id: null,
    ...overrides,
  };
  server.use(
    getGetV2ListLibraryAgentsMockHandler(async () => {
      await beforeAnswer();
      return { agents: [workflow], pagination: { ...PAGE, total_items: 1 } };
    }),
    getGetV2ListFavoriteLibraryAgentsMockHandler({
      agents: [],
      pagination: { ...PAGE, total_items: 0 },
    }),
    getGetV1ListAllExecutionsMockHandler([]),
    getGetV2GetFolderTreeMockHandler({ tree: [] }),
    getGetV2ListLibraryFoldersMockHandler({
      folders: [],
      pagination: { ...PAGE, total_items: 0 },
    }),
  );
}

async function menuItems() {
  await userEvent.click(
    await screen.findByRole("button", { name: "More actions" }),
  );
  await screen.findByRole("menuitem", { name: "Duplicate workflow" });
  return screen.getAllByRole("menuitem").map((item) => item.textContent);
}

test.each(["TEAM", "ORG"] as const)(
  "a workflow its %s owns can't go in a folder, so its card doesn't offer or drag into one",
  async (owner_type) => {
    serveWorkflow({ owner_type, can_delete: true });
    render(<LibraryPage />);

    const items = await menuItems();
    expect(items).not.toContain("Move to folder");
    expect(items).toContain("Delete workflow");
    expect(document.querySelector('[draggable="true"]')).toBeNull();
  },
);

test("a member who can't delete the team's workflow isn't offered Delete", async () => {
  serveWorkflow({ owner_type: "TEAM", can_delete: false });
  render(<LibraryPage />);

  expect(await menuItems()).not.toContain("Delete workflow");
});

test("with the role not checked, Delete is offered, and a refusal says why", async () => {
  serveWorkflow({ owner_type: "TEAM", can_delete: null });
  server.use(
    http.delete("*/api/library/agents/lib-billing", () =>
      HttpResponse.json(
        { detail: "Your role in this workspace doesn't allow this." },
        { status: 403 },
      ),
    ),
  );
  render(
    <>
      <LibraryPage />
      <Toaster />
    </>,
  );

  expect(await menuItems()).toContain("Delete workflow");
  await userEvent.click(
    screen.getByRole("menuitem", { name: "Delete workflow" }),
  );
  await userEvent.click(
    within(await screen.findByRole("dialog")).getByRole("button", {
      name: "Delete Workflow",
    }),
  );

  expect(await screen.findByText("Failed to delete workflow")).toBeDefined();
  expect(
    screen.getByText("Your role in this workspace doesn't allow this."),
  ).toBeDefined();
  expect(screen.queryByText("Workflow deleted")).toBeNull();
});

test("a person's own workflow keeps Move to folder and Delete", async () => {
  serveWorkflow({ owner_type: "USER", can_delete: true });
  render(<LibraryPage />);

  const items = await menuItems();
  expect(items).toContain("Move to folder");
  expect(items).toContain("Delete workflow");
  expect(document.querySelector('[draggable="true"]')).not.toBeNull();
});

test("the All tab has no count until the workflows arrive", async () => {
  let answer = () => {};
  const held = new Promise<void>((resolve) => (answer = resolve));
  serveWorkflow({}, async () => {
    await held;
    await delay(0);
  });
  render(<LibraryPage />);

  try {
    expect(await screen.findByRole("tab", { name: "All" })).toBeDefined();
    expect(screen.queryByText("All 0")).toBeNull();
  } finally {
    answer();
  }
  expect(await screen.findByRole("tab", { name: "All 1" })).toBeDefined();
});
