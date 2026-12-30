import { expect, test, type Locator, type Page } from "@playwright/test";

// The Library page in a real browser at phone widths: the controls and the
// content share one left and right edge just under the sidebar button, and an
// empty library shows both of its buttons without scrolling.
const FIXTURE = "/src/playwright/library-phone/index.html";
const WIDTHS = [320, 375, 402];
// What an iPhone's Safari leaves of a 402x874 screen between the status bar
// and its floating bottom bar.
const SAFARI = { width: 402, height: 729 };

const WORKFLOW = {
  id: "library-workflow",
  graph_id: "workflow",
  graph_version: 1,
  image_url: null,
  creator_name: "Test",
  creator_image_url: "",
  status: "COMPLETED",
  created_at: "2026-12-01T00:00:00Z",
  updated_at: "2026-12-01T00:00:00Z",
  name: "Weekly sales digest",
  description: "Sends a short summary every week.",
  input_schema: { type: "object", properties: {}, required: [] },
  output_schema: { type: "object", properties: {}, required: [] },
  credentials_input_schema: null,
  has_external_trigger: false,
  has_human_in_the_loop: false,
  trigger_setup_info: null,
  new_output: false,
  execution_count: 0,
  recent_executions: [],
  can_access_graph: true,
  is_latest_version: true,
  is_favorite: false,
  is_hidden: false,
  is_scheduled: false,
  settings: {
    human_in_the_loop_safe_mode: true,
    builder_chat_session_id: null,
  },
};

async function openLibrary(page: Page, workflows: (typeof WORKFLOW)[]) {
  function listOf(items: unknown[]) {
    return {
      total_items: items.length,
      total_pages: 1,
      current_page: 1,
      page_size: 20,
    };
  }
  await page.route("**/api/proxy/**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.endsWith("/library/agents")) {
      return route.fulfill({
        json: { agents: workflows, pagination: listOf(workflows) },
      });
    }
    if (path.endsWith("/library/agents/favorites")) {
      return route.fulfill({ json: { agents: [], pagination: listOf([]) } });
    }
    if (path.endsWith("/library/folders")) {
      return route.fulfill({ json: { folders: [], pagination: listOf([]) } });
    }
    if (path.endsWith("/executions")) return route.fulfill({ json: [] });
    return route.fulfill({ status: 404, json: { detail: "Not in this test" } });
  });
  await page.goto(FIXTURE);
}

async function boxOf(target: Locator) {
  await expect(target).toBeVisible();
  const box = await target.boundingBox();
  expect(box).not.toBeNull();
  return {
    left: Math.round(box!.x),
    right: Math.round(box!.x + box!.width),
    top: box!.y,
    bottom: box!.y + box!.height,
  };
}

function scrollsSideways(page: Page) {
  return page.evaluate(
    () => document.documentElement.scrollWidth > window.innerWidth,
  );
}

// The first load has Vite transform the page's whole module graph, which can
// take tens of seconds on a cold runner; no test below should pay that.
test.beforeAll(async ({ browser }, testInfo) => {
  testInfo.setTimeout(150_000);
  const page = await browser.newPage({
    baseURL: testInfo.project.use.baseURL,
  });
  page.setDefaultNavigationTimeout(120_000);
  await openLibrary(page, []);
  await page.getByText("Your library is empty").waitFor({ timeout: 60_000 });
  await page.close();
});

for (const width of WIDTHS) {
  test(`at ${width} px the controls and the workflows share both edges, just under the sidebar button`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 874 });
    await openLibrary(page, [WORKFLOW]);

    const card = await boxOf(page.getByTestId("library-agent-card").first());
    const sidebarButton = await boxOf(
      page.getByRole("button", { name: "Toggle Sidebar" }),
    );
    const importButton = await boxOf(
      page.getByRole("button", { name: "Import" }),
    );
    const search = await boxOf(
      page.getByRole("textbox", { name: "Search workflows" }),
    );
    const tabs = await boxOf(page.getByRole("tablist"));

    expect(importButton.top - sidebarButton.bottom).toBeLessThanOrEqual(24);
    for (const box of [importButton, search]) {
      expect(box.left).toBe(card.left);
      expect(box.right).toBe(card.right);
    }
    expect(tabs.left).toBe(card.left);
    expect(sidebarButton.left).toBe(card.left);
    expect(await scrollsSideways(page)).toBe(false);
  });

  test(`at ${width} px an empty library offers nothing to search`, async ({
    page,
  }) => {
    await page.setViewportSize({ width, height: 874 });
    await openLibrary(page, []);

    await expect(page.getByText("Your library is empty")).toBeVisible();
    await expect(
      page.getByRole("textbox", { name: "Search workflows" }),
    ).toBeHidden();
    expect(await scrollsSideways(page)).toBe(false);
  });
}

test("an empty library shows both of its buttons above Safari's bottom bar", async ({
  page,
}) => {
  await page.setViewportSize(SAFARI);
  await openLibrary(page, []);

  for (const name of ["Build a workflow", "Browse marketplace"]) {
    await expect(page.getByRole("link", { name })).toBeInViewport({ ratio: 1 });
  }
});

test("an empty library keeps its search field on a tablet", async ({
  page,
}) => {
  await page.setViewportSize({ width: 768, height: 1024 });
  await openLibrary(page, []);

  await expect(page.getByText("Your library is empty")).toBeVisible();
  await expect(
    page.getByRole("textbox", { name: "Search workflows" }),
  ).toBeVisible();
});
