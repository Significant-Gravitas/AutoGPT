import { expect, Locator, Page, Response } from "@playwright/test";
import { getSeededTestUser } from "../credentials/accounts";
import { getSelectors } from "../utils/selectors";
import { hidesWithin, waitForFirst } from "../utils/waits";
import { BasePage } from "./base.page";

export interface Agent {
  id: string;
  name: string;
  description: string;
  imageUrl?: string;
  seeRunsUrl: string;
  openInBuilderUrl: string;
}

export class LibraryPage extends BasePage {
  constructor(page: Page) {
    super(page);
  }

  async isLoaded(): Promise<boolean> {
    console.log(`checking if library page is loaded`);
    try {
      await this.page.waitForLoadState("domcontentloaded", { timeout: 10_000 });

      await this.page.waitForSelector('[data-testid="library-textbox"]', {
        state: "visible",
        timeout: 10_000,
      });

      console.log("Library page is loaded successfully");
      return true;
    } catch (error) {
      console.log("Library page failed to load:", error);
      return false;
    }
  }

  async navigateToLibrary(): Promise<void> {
    await this.page.goto("/library");
    await this.isLoaded();
  }

  async openSavedAgent(agentName: string): Promise<void> {
    await openSavedAgentInLibrary(this.page, agentName);
  }

  async waitForRunToComplete(timeout = 45000): Promise<void> {
    await waitForRunToComplete(this.page, timeout);
  }

  async getRunStatus(): Promise<string> {
    return getRunStatus(this.page);
  }

  async assertRunProducedOutput(timeout = 15000): Promise<void> {
    await assertRunProducedOutput(this.page, timeout);
  }

  async assertRunOutputValue(
    outputName: string,
    expectedValue: RegExp | string,
    timeout = 15000,
  ): Promise<void> {
    await assertRunOutputValue(this.page, outputName, expectedValue, timeout);
  }

  async clickExportAgent(): Promise<void> {
    await clickExportAgent(this.page);
  }

  async getAgentCount(): Promise<number> {
    const { getId } = getSelectors(this.page);
    const countText = await getId("agents-count").textContent();
    const match = countText?.match(/^(\d+)/);
    return match ? parseInt(match[1], 10) : 0;
  }

  async getAgentCountByListLength(): Promise<number> {
    const { getId } = getSelectors(this.page);
    const agentCards = await getId("library-agent-card").all();
    return agentCards.length;
  }

  async searchAgents(searchTerm: string): Promise<void> {
    console.log(`searching for agents with term: ${searchTerm}`);
    const { getId, getRole } = getSelectors(this.page);
    const searchInput = getRole("textbox", "Search workflows");
    // Cards render only after hydration; text typed before it never reaches onChange.
    await expect(getId("library-agent-card").first()).toBeVisible({
      timeout: 15000,
    });
    // The search applies after a debounce; until then the unfiltered list is clickable.
    const searchApplied = this.page.waitForResponse(
      (response) => isAgentListResponseFor(response, searchTerm),
      { timeout: 15000 },
    );
    await searchInput.fill(searchTerm);
    await expect(searchInput).toHaveValue(searchTerm);
    await searchApplied;
  }

  async clearSearch(): Promise<void> {
    console.log(`clearing search`);
    // Look for the clear button (X icon)
    const clearButton = this.page.locator(".lucide.lucide-x");
    const searchInput = this.page.getByRole("textbox", {
      name: "Search workflows",
    });
    if (await clearButton.isVisible()) {
      await clearButton.click();
    } else {
      // If no clear button, clear the search input directly
      await searchInput.fill("");
    }
    await expect(searchInput).toHaveValue("");
  }

  async selectSortOption(
    page: Page,
    sortOption: "Creation Date" | "Last Modified",
  ): Promise<void> {
    const { getRole } = getSelectors(page);
    await getRole("combobox").click();

    await getRole("option", sortOption).click();
  }

  async getCurrentSortOption(): Promise<string> {
    console.log(`getting current sort option`);
    try {
      const sortCombobox = this.page.getByRole("combobox");
      const currentOption = await sortCombobox.textContent();
      return currentOption?.trim() || "";
    } catch (error) {
      console.error("Error getting current sort option:", error);
      return "";
    }
  }

  async openUploadDialog(): Promise<void> {
    console.log(`opening upload dialog`);
    // Open the unified Import dialog first. A click that lands before the
    // page hydrates does nothing, so click again until the dialog shows.
    const importButton = this.page.getByRole("button", { name: "Import" });
    const dialog = this.page.getByRole("dialog", { name: "Import" });
    await expect(async () => {
      if (!(await dialog.isVisible())) {
        await importButton.click({ timeout: 2_000 });
      }
      await expect(dialog).toBeVisible({ timeout: 2_000 });
    }).toPass({ timeout: 20_000 });

    // Click the "AutoGPT workflow" tab
    await this.page.getByRole("tab", { name: "AutoGPT workflow" }).click();
  }

  async closeUploadDialog(): Promise<void> {
    await this.page.getByRole("button", { name: "Close" }).click();

    await this.page.getByRole("dialog", { name: "Import" }).waitFor({
      state: "hidden",
      timeout: 5_000,
    });
  }

  async isUploadDialogVisible(): Promise<boolean> {
    console.log(`checking if upload dialog is visible`);
    try {
      const dialog = this.page.getByRole("dialog", { name: "Import" });
      return await dialog.isVisible();
    } catch {
      return false;
    }
  }

  async fillUploadForm(agentName: string, description: string): Promise<void> {
    console.log(
      `filling upload form with name: ${agentName}, description: ${description}`,
    );

    // Fill agent name
    await this.page
      .getByRole("textbox", { name: "Workflow name" })
      .fill(agentName);

    // Fill description
    await this.page
      .getByRole("textbox", { name: "Workflow description" })
      .fill(description);
  }

  async isUploadButtonEnabled(): Promise<boolean> {
    console.log(`checking if upload button is enabled`);
    try {
      const uploadButton = this.page.getByRole("button", {
        name: "Upload",
      });
      return await uploadButton.isEnabled();
    } catch {
      return false;
    }
  }

  async getAgents(): Promise<Agent[]> {
    const { getId } = getSelectors(this.page);
    const agents: Agent[] = [];

    await getId("library-agent-card")
      .first()
      .waitFor({ state: "visible", timeout: 10_000 });
    const agentCards = await getId("library-agent-card").all();

    for (const card of agentCards) {
      const agent = await readAgentCard(card);
      if (agent.name && agent.id) agents.push(agent);
    }

    console.log(`found ${agents.length} agents`);
    return agents;
  }

  async clickAgent(agent: Agent): Promise<void> {
    const { getId } = getSelectors(this.page);
    const nameElement = getId("library-agent-card-name").filter({
      hasText: agent.name,
    });
    await nameElement.first().click();
  }

  async clickSeeRuns(agent: Agent): Promise<void> {
    console.log(`clicking see runs for agent: ${agent.name}`);

    const { getId } = getSelectors(this.page);
    const agentCard = getId("library-agent-card").filter({
      hasText: agent.name,
    });
    const seeRunsLink = getId("library-agent-card-see-runs-link", agentCard);
    await seeRunsLink.first().click();
  }

  async clickOpenInBuilder(agent: Agent): Promise<void> {
    console.log(`clicking open in builder for agent: ${agent.name}`);

    const agentCard = this.page
      .getByTestId("library-agent-card")
      .filter({ hasText: agent.name });

    // The "Edit workflow" link is inside the three-dot dropdown menu.
    // Open the menu first, then click the builder link.
    const menuTrigger = agentCard.getByRole("button", {
      name: "More actions",
    });
    await menuTrigger.first().click();

    const builderLink = this.page.getByTestId(
      "library-agent-card-open-in-builder-link",
    );
    await builderLink.first().click();
  }

  async waitForAgentsToLoad(): Promise<void> {
    const { getId } = getSelectors(this.page);
    await expect
      .poll(
        async () => {
          const [agentCardVisible, agentsCountVisible] = await Promise.all([
            getId("library-agent-card")
              .first()
              .isVisible()
              .catch(() => false),
            getId("agents-count")
              .isVisible()
              .catch(() => false),
          ]);

          return agentCardVisible || agentsCountVisible;
        },
        { timeout: 10_000 },
      )
      .toBe(true);
  }

  async getSearchValue(): Promise<string> {
    console.log(`getting search input value`);
    try {
      const searchInput = this.page.getByRole("textbox", {
        name: "Search workflows",
      });
      return await searchInput.inputValue();
    } catch {
      return "";
    }
  }

  async hasNoAgentsMessage(): Promise<boolean> {
    const { getText } = getSelectors(this.page);
    const noAgentsText = getText("0 agents");
    return noAgentsText.isVisible();
  }

  async scrollToBottom(): Promise<void> {
    console.log(`scrolling to bottom to trigger pagination`);
    await this.page.keyboard.press("End");
  }

  async scrollDown(): Promise<void> {
    console.log(`scrolling down to trigger pagination`);
    await this.page.keyboard.press("PageDown");
  }

  // Returns true if more agents loaded, false if we're on the last page.
  // Callers must distinguish these cases so a broken pagination pipeline
  // doesn't quietly look like "we reached the end".
  async scrollToLoadMore(): Promise<boolean> {
    const initialCount = await this.getAgentCountByListLength();
    console.log(`Initial agent count (DOM cards): ${initialCount}`);

    await this.scrollToBottom();

    try {
      await this.page.waitForFunction(
        (prevCount) =>
          document.querySelectorAll('[data-testid="library-agent-card"]')
            .length > prevCount,
        initialCount,
        { timeout: 10000 },
      );
      return true;
    } catch {
      // No new cards — caller should verify this is actually the last page
      // (e.g., by comparing against `getAgentCount()`), not a broken fetch.
      return false;
    }
  }

  async testPagination(): Promise<{
    initialCount: number;
    finalCount: number;
    hasMore: boolean;
  }> {
    const initialCount = await this.getAgentCountByListLength();
    await this.scrollToLoadMore();
    const finalCount = await this.getAgentCountByListLength();

    const hasMore = finalCount > initialCount;
    return {
      initialCount,
      finalCount,
      hasMore,
    };
  }

  async getAgentsWithPagination(): Promise<Agent[]> {
    console.log(`getting all agents with pagination`);

    let allAgents: Agent[] = [];
    let previousCount = 0;
    let currentCount = 0;
    const maxAttempts = 5; // Prevent infinite loop
    let attempts = 0;

    do {
      previousCount = currentCount;

      // Get current agents
      const currentAgents = await this.getAgents();
      allAgents = currentAgents;
      currentCount = currentAgents.length;

      console.log(`Attempt ${attempts + 1}: Found ${currentCount} agents`);

      // Try to load more by scrolling
      await this.scrollToLoadMore();

      attempts++;
    } while (currentCount > previousCount && attempts < maxAttempts);

    console.log(`Total agents found with pagination: ${allAgents.length}`);
    return allAgents;
  }

  async waitForPaginationLoad(): Promise<void> {
    // Wait until the agent count header stops changing. Poll every 500ms
    // and declare stable after two consecutive equal reads, capped at 10s.
    // The previous implementation had no delay between reads and so hit
    // "stable" instantly — effectively a no-op.
    const deadline = Date.now() + 10000;
    let previousCount = -1;
    let stableChecks = 0;

    while (Date.now() < deadline && stableChecks < 2) {
      const currentCount = await this.getAgentCount();
      if (currentCount === previousCount) {
        stableChecks += 1;
      } else {
        stableChecks = 0;
        previousCount = currentCount;
      }
      await this.page.waitForTimeout(500);
    }
  }

  async scrollAndWaitForNewAgents(): Promise<number> {
    const initialCount = await this.getAgentCountByListLength();

    await this.scrollDown();

    await this.waitForPaginationLoad();

    const finalCount = await this.getAgentCountByListLength();
    const newAgentsLoaded = finalCount - initialCount;

    console.log(
      `Loaded ${newAgentsLoaded} new agents (${initialCount} -> ${finalCount})`,
    );

    return newAgentsLoaded;
  }

  async isPaginationWorking(): Promise<boolean> {
    const newAgentsLoaded = await this.scrollAndWaitForNewAgents();
    return newAgentsLoaded > 0;
  }
}

// "See tasks" and the menu's "Edit agent" are a button and a closed menu, so
// the card has no hrefs to read; it carries its library agent id instead.
// The builder link needs the graph id, which only the import flow knows.
async function readAgentCard(
  card: Locator,
  openInBuilderUrl = "",
): Promise<Agent> {
  const id = (await card.getAttribute("data-agent-id")) ?? "";
  const name = await card.getByTestId("library-agent-card-name").textContent();
  return {
    id,
    name: name?.trim() ?? "",
    description: "",
    seeRunsUrl: id ? `/library/agents/${id}` : "",
    openInBuilderUrl,
  };
}

function isAgentListResponseFor(
  response: Response,
  searchTerm: string,
): boolean {
  const url = new URL(response.url());
  return (
    url.pathname.endsWith("/api/internal/library/agents") &&
    url.searchParams.get("search_term") === searchTerm
  );
}

// Locator functions
export function getLibraryTab(page: Page): Locator {
  return page.locator('a[href="/library"]');
}

export function getAgentCards(page: Page): Locator {
  return page.getByTestId("library-agent-card");
}

export function getNewRunButton(page: Page): Locator {
  return page.getByRole("button", { name: "New run" });
}

export function getAgentTitle(page: Page): Locator {
  return page.locator("h1").first();
}

// Action functions
export async function navigateToLibrary(page: Page): Promise<void> {
  await getLibraryTab(page).click();
  await page.waitForURL(/.*\/library/);
}

export async function clickFirstAgent(page: Page): Promise<void> {
  const firstAgent = getAgentCards(page).first();
  await firstAgent.click();
}

export async function navigateToAgentByName(
  page: Page,
  agentName: string,
): Promise<void> {
  const agentCard = getAgentCards(page).filter({ hasText: agentName }).first();
  // Wait for the agent card to be visible before clicking
  // This handles async loading of agents after page navigation
  await agentCard.waitFor({ state: "visible", timeout: 15000 });
  // Click the link inside the card to navigate reliably through
  // the motion.div + draggable wrapper layers.
  const link = agentCard.locator('a[href*="/library/agents/"]').first();
  await link.click();
}

export async function clickRunButton(page: Page): Promise<void> {
  const setupTaskButton = page.getByRole("button", {
    name: /Setup your task/i,
  });
  const newTaskButton = page.getByRole("button", {
    name: /^New workflow task$/i,
  });
  const rerunTaskButton = page.getByRole("button", { name: /Rerun task/i });
  const runNowButton = page.getByRole("button", { name: /Run now/i });
  const actionButtons = [
    setupTaskButton,
    newTaskButton,
    rerunTaskButton,
    runNowButton,
  ];

  await page.waitForLoadState("domcontentloaded");

  // The page is ready once one of these task buttons shows; they render
  // after the agent's data has loaded.
  const timeoutAt = Date.now() + 20000;

  while (Date.now() < timeoutAt) {
    if (
      await setupTaskButton
        .first()
        .isVisible()
        .catch(() => false)
    ) {
      const clicked = await clickActionButton(setupTaskButton.first());
      if (!clicked) {
        await page.waitForTimeout(250);
        continue;
      }

      const runDialog = await waitForRunDialog(page);
      await fillVisibleTaskInputs(runDialog);
      await clickStartOrSimulateTask(page, runDialog);
      return;
    }

    if (
      await newTaskButton
        .first()
        .isVisible()
        .catch(() => false)
    ) {
      const clicked = await clickActionButton(newTaskButton.first());
      if (!clicked) {
        await page.waitForTimeout(250);
        continue;
      }

      const runDialog = await waitForRunDialog(page);
      await fillVisibleTaskInputs(runDialog);
      await clickStartOrSimulateTask(page, runDialog);
      return;
    }

    if (
      await rerunTaskButton
        .first()
        .isVisible()
        .catch(() => false)
    ) {
      const clicked = await clickActionButton(rerunTaskButton.first());
      if (!clicked) {
        await page.waitForTimeout(250);
        continue;
      }

      return;
    }

    if (
      await runNowButton
        .first()
        .isVisible()
        .catch(() => false)
    ) {
      const clicked = await clickActionButton(runNowButton.first());
      if (!clicked) {
        await page.waitForTimeout(250);
        continue;
      }

      return;
    }

    await page.waitForTimeout(250);
  }

  const visibleButtons = await page
    .getByRole("button")
    .evaluateAll((elements) =>
      elements
        .filter((element) => {
          const htmlElement = element as HTMLElement;
          const rect = htmlElement.getBoundingClientRect();
          return rect.width > 0 && rect.height > 0;
        })
        .map((element) => element.textContent?.trim())
        .filter(Boolean),
    );

  throw new Error(
    `Could not find run/start task button. URL: ${page.url()}. Visible buttons: ${visibleButtons.join(", ") || "none"}. Expected one of: ${actionButtons
      .map((button) => button.toString())
      .join(", ")}`,
  );
}

async function clickActionButton(button: Locator): Promise<boolean> {
  try {
    await expect(button).toBeVisible({ timeout: 2000 });
    await expect(button).toBeEnabled({ timeout: 2000 });
    await button.click({ timeout: 3000 });
    return true;
  } catch {
    return false;
  }
}

async function waitForRunDialog(page: Page): Promise<Locator> {
  const runDialog = page
    .locator("[data-dialog-content]")
    .filter({
      has: page.getByRole("button", { name: /^Start Task$/i }),
    })
    .last();
  await expect(runDialog).toBeVisible({ timeout: 15000 });
  return runDialog;
}

// The page of a run other than the one open before Start Task: a run already
// selected when the dialog opened must not pass for the run it starts.
function isOnNewRunDetail(page: Page, previousRunID: string | null): boolean {
  const currentUrl = new URL(page.url());
  const runID = currentUrl.searchParams.get("activeItem");
  return (
    currentUrl.searchParams.get("activeTab") === "runs" &&
    Boolean(runID) &&
    runID !== previousRunID
  );
}

// Start Task holds the run behind this popup the first time a workflow with
// safety checks on runs; otherwise the run starts and its page opens. Wait
// for whichever comes first.
async function dismissRunSafetyPopup(
  page: Page,
  previousRunID: string | null,
): Promise<void> {
  const safetyPopup = page
    .locator("[data-dialog-content]")
    .filter({
      has: page.getByText("Safety Checks Enabled", { exact: true }),
    })
    .last();

  const first = await waitForFirst(
    {
      run: () => isOnNewRunDetail(page, previousRunID),
      popup: () => safetyPopup.isVisible(),
    },
    {
      timeout: 15000,
      message: "Start Task should open the run or the safety popup",
    },
  );
  if (first === "run") return;

  await safetyPopup.getByRole("button", { name: /^Got it$/i }).click();
  await expect(safetyPopup).toBeHidden({ timeout: 10000 });
}

async function clickStartOrSimulateTask(
  page: Page,
  runDialog: Locator,
): Promise<void> {
  const startBtn = runDialog.getByRole("button", { name: /^Start Task$/i });
  // Happy-path tests must exercise a real run — do NOT fall back to the
  // "Simulate" button if Start fails, because a broken Start code path is
  // exactly the regression these tests exist to catch.
  await expect(startBtn).toBeVisible({ timeout: 10000 });
  await expect(startBtn).toBeEnabled({ timeout: 10000 });
  const previousRunID = new URL(page.url()).searchParams.get("activeItem");
  await startBtn.click();
  await dismissRunSafetyPopup(page, previousRunID);

  await expect
    .poll(() => isOnNewRunDetail(page, previousRunID), {
      timeout: 15000,
      message:
        "Start Task click did not open a new run's page (?activeTab=runs&activeItem=<a new id>)",
    })
    .toBe(true);
}

async function fillVisibleTaskInputs(container: Page | Locator): Promise<void> {
  const seededEmail = getSeededTestUser("smokeMarketplace").email;
  const inputs = container.locator(
    'input:visible:not([type="hidden"]):not([type="file"]):not([disabled]), textarea:visible:not([disabled])',
  );
  const inputCount = await inputs.count();

  for (let index = 0; index < inputCount; index += 1) {
    const input = inputs.nth(index);
    const currentValue = await input.inputValue().catch(() => "");
    if (currentValue.trim()) {
      continue;
    }

    const type = (await input.getAttribute("type"))?.toLowerCase() ?? "text";
    const inputMetadata = await input.evaluate((element) => {
      const formField = element as HTMLInputElement | HTMLTextAreaElement;
      const closestLabel = formField.closest("label")?.textContent ?? "";
      const forLabel = formField.id
        ? (document.querySelector(`label[for="${CSS.escape(formField.id)}"]`)
            ?.textContent ?? "")
        : "";

      return {
        placeholder: formField.getAttribute("placeholder") ?? "",
        ariaLabel: formField.getAttribute("aria-label") ?? "",
        name: formField.getAttribute("name") ?? "",
        labelText: `${closestLabel} ${forLabel}`.trim(),
      };
    });
    const fieldDescriptor = [
      inputMetadata.placeholder,
      inputMetadata.ariaLabel,
      inputMetadata.name,
      inputMetadata.labelText,
    ]
      .join(" ")
      .toLowerCase();

    if (type === "checkbox" || type === "radio") {
      continue;
    }

    const value =
      type === "email" || fieldDescriptor.includes("email")
        ? seededEmail
        : type === "number" ||
            /\b(a|b)\b/.test(fieldDescriptor) ||
            fieldDescriptor.includes("number")
          ? "1"
          : "e2e-input";

    await input.fill(value).catch(() => {});
  }
}

export async function clickNewRunButton(page: Page): Promise<void> {
  await getNewRunButton(page).click();
}

export async function runAgent(page: Page): Promise<void> {
  await clickRunButton(page);
}

export async function waitForAgentPageLoad(
  page: Page,
  agentName?: string,
): Promise<void> {
  await page.waitForURL(/.*\/library\/agents\/[^/]+/);
  // Wait for the primary content area to be present so the page has settled
  // into its final state (empty view vs sidebar view)
  await page.waitForLoadState("domcontentloaded");

  // Transient "Something went wrong — All connection attempts failed" error
  // boundary appears when the library agent page loads before the backend
  // has indexed a newly-cloned agent (race between marketplace "Add to
  // Library" and backend availability). It shows once the page's fetch
  // fails, so wait for it or the workflow, and retry it up to 3 times. The
  // error wins a tie: the sidebar's New workflow task button stays up beside
  // a failed page's error card.
  const errorHeading = page
    .getByText("Something went wrong", { exact: false })
    .first();
  for (let retries = 0; ; retries += 1) {
    const shown = await waitForFirst(
      {
        error: () => errorHeading.isVisible(),
        workflow: async () =>
          (await getVisibleAgentDetailSurface(page)) !== "pending",
      },
      {
        timeout: 30000,
        message: "the Library agent page should show the workflow or an error",
      },
    );
    if (shown === "workflow") break;
    if (retries === 3) {
      throw new Error(
        "Library agent page remained on the connection-failure screen after 3 retries",
      );
    }
    // The error card draws its Try Again button along with its heading.
    const tryAgain = page.getByRole("button", { name: "Try Again" });
    if (await tryAgain.isVisible().catch(() => false)) {
      await tryAgain.click();
    } else {
      await page.reload();
    }
    await page.waitForLoadState("domcontentloaded");
    // The card keeps its heading up while Try Again's request is in flight,
    // so the next check would count that same retry again. Let it settle
    // first: the card gone, or still up after 10 s (it failed again).
    await hidesWithin(errorHeading, 10000);
  }

  await waitForAgentDetailShell(page, agentName);
}

async function waitForLibraryListToLeave(page: Page): Promise<void> {
  const librarySearch = page.getByTestId("library-textbox");
  await expect
    .poll(
      async () => {
        const count = await librarySearch.count();
        if (count === 0) {
          return "gone";
        }

        if (
          !(await librarySearch
            .first()
            .isVisible()
            .catch(() => false))
        ) {
          return "gone";
        }

        return "visible";
      },
      { timeout: 15000 },
    )
    .toBe("gone");
}

async function getVisibleAgentDetailSurface(page: Page): Promise<string> {
  const visibleSurfaces: Array<[string, Locator]> = [
    [
      "about-agent",
      page.getByText("About this workflow", { exact: true }).first(),
    ],
    [
      "setup-task",
      page.getByRole("button", { name: /^Setup your task$/i }).first(),
    ],
    [
      "new-task",
      page.getByRole("button", { name: /^New workflow task$/i }).first(),
    ],
    ["scheduled-tab", page.getByRole("tab", { name: /^Scheduled$/i }).first()],
  ];

  for (const [surface, locator] of visibleSurfaces) {
    if (await locator.isVisible().catch(() => false)) {
      return surface;
    }
  }

  return "pending";
}

async function waitForAgentDetailShell(
  page: Page,
  agentName?: string,
): Promise<void> {
  await waitForLibraryListToLeave(page);

  await expect(
    page.getByRole("link", { name: "My Library" }).first(),
  ).toBeVisible({
    timeout: 15000,
  });

  if (agentName) {
    await expect(
      page
        .locator(`a[href*="/library/agents/"]`)
        .filter({ hasText: agentName })
        .first(),
    ).toBeVisible({ timeout: 15000 });
  }

  await expect
    .poll(() => getVisibleAgentDetailSurface(page), { timeout: 15000 })
    .not.toBe("pending");
}

export async function getAgentName(page: Page): Promise<string> {
  return (await getAgentTitle(page).textContent()) || "";
}

export async function isLoaded(page: Page): Promise<boolean> {
  return await page.locator("h1").isVisible();
}

const SUCCESS_RUN_STATUS = "completed";
// A run whose step failed still ends COMPLETED; its badge says so.
const FAILURE_RUN_STATUSES = new Set([
  "failed",
  "terminated",
  "incomplete",
  "completed with errors",
]);
const RUN_ERROR_RECOVERY_GRACE_PERIOD_MS = 1500;
const RUN_ERROR_RECOVERY_ATTEMPTS = 2;

/**
 * Assert that a completed run actually produced output.
 *
 * Waits for the Output panel to render the run's outputs (their "Copy all
 * text outputs" action). The "No output from this run." placeholder being
 * absent proves nothing on its own: it is also absent while the panel is
 * still loading or another tab is open.
 *
 * This catches the "agent runs but produces nothing" failure mode
 * (disconnected edges, broken graph, runtime crash before any output node
 * fired) — the exact regression that ACCEPTED_RUN_STATUSES previously hid.
 */
export async function assertRunProducedOutput(
  page: Page,
  timeout = 15000,
): Promise<void> {
  await openRunOutputTab(page);

  // A completed run must surface output on the CURRENT render without a
  // page reload. Reloading to "rule out stale cache" would mask a real
  // user-visible regression where the frontend only shows output after a
  // manual refresh.
  await expect(
    page.getByRole("button", { name: "Copy all text outputs" }),
    "run completed but shows no output — broken graph, missing output node, or stale React Query cache",
  ).toBeVisible({ timeout });
  await expect(
    page.getByText("No output from this run.", { exact: true }),
  ).toBeHidden();
}

function escapeRegex(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

async function openRunOutputTab(page: Page): Promise<void> {
  const outputTab = page.getByRole("tab", { name: /^Output$/i }).first();
  if (await outputTab.isVisible().catch(() => false)) {
    await outputTab.click();
    return;
  }

  const outputButton = page.getByRole("button", { name: /^Output$/i }).first();
  if (await outputButton.isVisible().catch(() => false)) {
    await outputButton.click();
  }
}

export async function assertRunOutputValue(
  page: Page,
  outputName: string,
  expectedValue: RegExp | string,
  timeout = 15000,
): Promise<void> {
  await openRunOutputTab(page);

  const outputLabel = page.locator("p.capitalize:visible").filter({
    hasText: new RegExp(`^${escapeRegex(outputName)}$`, "i"),
  });

  await expect(
    outputLabel,
    `run output should include output key "${outputName}"`,
  ).toBeVisible({ timeout });

  const outputValue = outputLabel.locator("xpath=following-sibling::*[1]");
  if (expectedValue instanceof RegExp) {
    await expect(
      outputValue,
      `run output value for "${outputName}" should match ${expectedValue.toString()}`,
    ).toHaveText(expectedValue, { timeout });
    return;
  }

  await expect(
    outputValue,
    `run output value for "${outputName}" should be "${expectedValue}"`,
  ).toHaveText(expectedValue, { timeout });
}

export async function waitForRunToComplete(
  page: Page,
  timeout = 45000,
): Promise<void> {
  const start = Date.now();
  let lastStatus = "unknown";
  let runErrorDetectedAt: number | null = null;
  let recoveryAttempts = 0;
  while (Date.now() - start < timeout) {
    lastStatus = await getRunStatus(page);
    if (lastStatus === SUCCESS_RUN_STATUS) {
      return;
    }
    if (lastStatus === "error") {
      runErrorDetectedAt ??= Date.now();
      if (
        Date.now() - runErrorDetectedAt >=
        RUN_ERROR_RECOVERY_GRACE_PERIOD_MS
      ) {
        if (recoveryAttempts >= RUN_ERROR_RECOVERY_ATTEMPTS) {
          throw new Error(`Run reached terminal failure state "${lastStatus}"`);
        }
        recoveryAttempts += 1;
        runErrorDetectedAt = null;
        await page.reload();
        await waitForAgentPageLoad(page);
        continue;
      }
    } else {
      runErrorDetectedAt = null;
    }
    if (FAILURE_RUN_STATUSES.has(lastStatus)) {
      throw new Error(`Run reached terminal failure state "${lastStatus}"`);
    }
    await page.waitForTimeout(250);
  }
  throw new Error(
    `waitForRunToComplete timed out after ${timeout}ms — last status was "${lastStatus}" (expected "${SUCCESS_RUN_STATUS}")`,
  );
}

export function getActiveItemId(page: Page): string | null {
  return new URL(page.url()).searchParams.get("activeItem");
}

export async function importAgentFromFile(
  page: Page,
  filePath: string,
  agentName: string,
  description: string = "PR E2E library coverage",
): Promise<{
  libraryPage: LibraryPage;
  importedAgent: Agent;
  graphID: string;
}> {
  const libraryPage = new LibraryPage(page);
  const importDialog = page.getByRole("dialog", { name: "Import" });

  await page.goto("/library");
  await libraryPage.openUploadDialog();
  await libraryPage.fillUploadForm(agentName, description);

  const fileInput = importDialog.locator('input[type="file"]');
  await fileInput.setInputFiles(filePath);
  const uploadButton = importDialog.getByRole("button", { name: "Upload" });
  await expect(uploadButton).toBeEnabled({
    timeout: 10000,
  });
  await uploadButton.click();
  const uploadingButton = importDialog.getByRole("button", {
    name: /Uploading\.\.\./i,
  });
  const sawUploadingState = await uploadingButton
    .waitFor({ state: "visible", timeout: 2000 })
    .then(() => true)
    .catch(() => false);
  if (sawUploadingState) {
    // The import loads /build as soon as the graph is saved, often in the
    // middle of this read, so a failed read is retried rather than taken as
    // a disabled button. Only a page that has left for /build, or a button
    // that is gone, has nothing left to check.
    const visibleUploadingButton = uploadingButton
      .filter({ visible: true })
      .first();
    let uploadingState:
      | Awaited<ReturnType<typeof readUploadingState>>
      | undefined;
    await expect(async () => {
      uploadingState = await readUploadingState(page, visibleUploadingButton);
    }, 'the "Uploading..." button should be readable').toPass({
      timeout: 30000,
    });
    expect(
      uploadingState,
      'upload button should be disabled while "Uploading..." is visible',
    ).not.toBe("enabled");
  }

  // Upload → backend creates the graph → router pushes /build?flowID=...
  // This pipeline includes file parsing plus a backend graph creation call.
  // On a cold stack it can take longer than a normal UI transition, so poll
  // for the real terminal states: builder navigation or an explicit error.
  await expect
    .poll(
      async () => {
        if (/\/build/.test(page.url())) {
          return "build";
        }

        const uploadFailed = await page
          .getByText("Error Uploading workflow")
          .isVisible()
          .catch(() => false);
        if (uploadFailed) {
          return "failed";
        }

        return "pending";
      },
      {
        timeout: 60000,
        message:
          "agent import should either navigate to /build or surface an explicit upload error toast",
      },
    )
    .toBe("build");
  await expect(page).toHaveURL(/\/build\?.*flowID=/, { timeout: 15000 });
  const builderURL = new URL(page.url());
  const graphID = builderURL.searchParams.get("flowID") ?? "";
  const openInBuilderUrl = `${builderURL.pathname}${builderURL.search}`;

  // Import should produce a real graph, not an empty canvas. Lazy-import
  // BuildPage locally to avoid a circular dependency between the two
  // page-object modules.
  const { BuildPage } = await import("./build.page");
  const importedBuildPage = new BuildPage(page);
  await importedBuildPage.waitForNodeOnCanvas();
  const importedNodeCount = await importedBuildPage.getNodeCount();
  expect(
    importedNodeCount,
    "imported agent must render at least one node on canvas",
  ).toBeGreaterThan(0);

  await page.goto("/library");
  await libraryPage.searchAgents(agentName);

  // Look up the specific imported card directly rather than calling
  // getAgents() in a loop. getAgents() iterates every visible card and
  // reads hrefs via `.getAttribute`, which deadlocks if the library list
  // re-renders mid-iteration (previously caused this test to hang 120s on
  // the 8th card). A filter-based lookup on the agent name is both faster
  // and immune to list churn.
  const { getId } = getSelectors(page);
  const importedCard = getId("library-agent-card")
    .filter({ hasText: agentName })
    .first();
  await expect(
    importedCard,
    `imported agent card "${agentName}" must appear in the library search results`,
  ).toBeVisible({ timeout: 15000 });

  const importedAgent = await readAgentCard(importedCard, openInBuilderUrl);
  expect(
    importedAgent.name,
    "imported agent name should contain the requested name",
  ).toContain(agentName);
  expect(
    importedAgent.id,
    "imported agent card should carry its library agent id",
  ).not.toBe("");

  return { libraryPage, importedAgent, graphID };
}

async function readUploadingState(page: Page, button: Locator) {
  if (/\/build/.test(page.url()) || (await button.count()) === 0) {
    return "gone";
  }
  return (await button.isEnabled({ timeout: 1000 })) ? "enabled" : "disabled";
}

export async function openSavedAgentInLibrary(
  page: Page,
  agentName: string,
): Promise<void> {
  const libraryPage = new LibraryPage(page);

  await page.goto("/library");
  await libraryPage.waitForAgentsToLoad();
  await libraryPage.searchAgents(agentName);
  await navigateToAgentByName(page, agentName);
  await waitForAgentPageLoad(page, agentName);
}

async function waitForExportActionSurface(
  page: Page,
): Promise<"direct" | "menu"> {
  await expect
    .poll(
      async () => {
        if (
          await getFirstVisibleLocator(
            page,
            "button",
            "Export workflow to file",
          )
        ) {
          return "direct";
        }

        if (await getFirstVisibleLocator(page, "button", "More actions")) {
          return "menu";
        }

        return "pending";
      },
      { timeout: 30000 },
    )
    .not.toBe("pending");

  if (await getFirstVisibleLocator(page, "button", "Export workflow to file")) {
    return "direct";
  }

  return "menu";
}

async function getFirstVisibleLocator(
  page: Page,
  role: "button" | "menuitem",
  name: string,
): Promise<Locator | null> {
  const locator = page.getByRole(role, { name });
  const count = await locator.count();

  for (let index = 0; index < count; index += 1) {
    const candidate = locator.nth(index);
    if (await candidate.isVisible().catch(() => false)) {
      return candidate;
    }
  }

  return null;
}

export async function clickExportAgent(page: Page): Promise<void> {
  const exportSurface = await waitForExportActionSurface(page);

  if (exportSurface === "direct") {
    const directExportButton = await getFirstVisibleLocator(
      page,
      "button",
      "Export workflow to file",
    );
    if (!directExportButton) {
      throw new Error(
        "Export button was not visible after export surface resolved",
      );
    }

    await directExportButton.click({ timeout: 15000 });
    return;
  }

  const moreActionsButtons = page.getByRole("button", { name: "More actions" });
  const moreActionsCount = await moreActionsButtons.count();

  for (let index = 0; index < moreActionsCount; index += 1) {
    const moreActionsButton = moreActionsButtons.nth(index);

    if (!(await moreActionsButton.isVisible().catch(() => false))) {
      continue;
    }

    await moreActionsButton.click({ timeout: 15000 });

    const exportMenuItem = await getFirstVisibleLocator(
      page,
      "menuitem",
      "Export workflow to file",
    );
    if (exportMenuItem) {
      await exportMenuItem.click({ timeout: 15000 });
      return;
    }

    await page.keyboard.press("Escape").catch(() => {});
  }

  throw new Error(
    "Export action was not available from any visible More actions menu",
  );
}

// The run status is rendered by RunStatusBadge as lowercase text inside a
// `.capitalize` element (uppercased via CSS). Scoping to that class prevents
// false positives from free-text occurrences of words like "completed"
// elsewhere on the page (filter chips, tooltips, etc.).
const RUN_STATUS_WORDS = [
  "completed",
  "completed with errors",
  "failed",
  "terminated",
  "incomplete",
  "queued",
  "review",
  "running",
] as const;

export async function getRunStatus(page: Page): Promise<string> {
  // 1. Detect React error boundary first — fast loud failure if the page
  //    crashed mid-run, instead of polling until timeout. This reads the
  //    page as it is now; callers that wait for a status poll it.
  const errorBoundary = page.getByText(
    /Something went wrong|We had the following error|Application error/i,
  );
  if (
    await errorBoundary
      .first()
      .isVisible()
      .catch(() => false)
  ) {
    return "error";
  }

  // 2. Read the status from the scoped RunStatusBadge element. This is the
  //    only source of truth — no free-text matching across the whole page,
  //    no spinner heuristics that confuse a skeleton loader with a live run.
  const badges = page.locator(".capitalize");
  const badgeCount = await badges.count().catch(() => 0);
  for (let i = 0; i < badgeCount; i += 1) {
    const badge = badges.nth(i);
    if (!(await badge.isVisible().catch(() => false))) continue;
    const text = ((await badge.textContent()) ?? "").trim().toLowerCase();
    if ((RUN_STATUS_WORDS as readonly string[]).includes(text)) {
      return text;
    }
  }

  return "unknown";
}
