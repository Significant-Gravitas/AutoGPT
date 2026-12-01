import { expect, Page } from "@playwright/test";
import path from "path";
import { BasePage } from "./base.page";
import { getSelectors } from "../utils/selectors";
import { showsWithin } from "../utils/waits";

const DETERMINISTIC_MARKETPLACE_AGENT_SEARCH = "E2E Calculator Agent";

// Small local PNG selected in the publish flow to satisfy the "at least one
// image is required" rule. The upload request itself is stubbed (see
// submitAgentForReview) because the CI stack has no GCS media bucket — so the
// file content is irrelevant, only that a file is chosen.
const THUMBNAIL_FIXTURE_PATH = path.join(
  __dirname,
  "../assets/test-thumbnail.png",
);

// The store media upload endpoint requires a configured GCS bucket, which the
// E2E stack does not provide. Stub it with a local asset URL: this test covers
// the publish → track → delete dashboard flow, not GCS storage. The stubbed URL
// is served locally (no external fetch) and satisfies the image-required rule.
const STUBBED_THUMBNAIL_URL = "/placeholder.png";

export class MarketplacePage extends BasePage {
  constructor(page: Page) {
    super(page);
  }

  async goto(page: Page) {
    await page.goto("/marketplace");
    await page
      .locator(
        '[data-testid="store-card"], [data-testid="featured-store-card"]',
      )
      .first()
      .waitFor({ state: "visible", timeout: 20000 });
  }

  async getMarketplaceTitle(page: Page) {
    const { getText } = getSelectors(page);
    return getText("Explore AI workflows", { exact: false });
  }

  async getCreatorsSection(page: Page) {
    const { getId, getText } = getSelectors(page);
    return getId("creators-section") || getText("Creators", { exact: false });
  }

  async getAgentsSection(page: Page) {
    const { getId, getText } = getSelectors(page);
    return getId("agents-section") || getText("Agents", { exact: false });
  }

  async getCreatorsLink(page: Page) {
    const { getLink } = getSelectors(page);
    return getLink(/creators/i);
  }

  async getAgentsLink(page: Page) {
    const { getLink } = getSelectors(page);
    return getLink(/agents/i);
  }

  async getSearchInput(page: Page) {
    const visibleSearchInput = page
      .locator('[data-testid="store-search-input"]:visible')
      .first();
    if (await visibleSearchInput.isVisible().catch(() => false)) {
      return visibleSearchInput;
    }

    const { getField, getId } = getSelectors(page);
    return getId("store-search-input").first() || getField(/search/i).first();
  }

  async getFilterDropdown(page: Page) {
    const { getId, getButton } = getSelectors(page);
    return getId("filter-dropdown") || getButton(/filter/i);
  }

  async searchFor(query: string, page: Page) {
    const searchInput = await this.getSearchInput(page);
    await searchInput.fill(query);
    await searchInput.press("Enter");
  }

  async clickCreators(page: Page) {
    const creatorsLink = await this.getCreatorsLink(page);
    await creatorsLink.click();
  }

  async clickAgents(page: Page) {
    const agentsLink = await this.getAgentsLink(page);
    await agentsLink.click();
  }

  async openFilter(page: Page) {
    const filterDropdown = await this.getFilterDropdown(page);
    await filterDropdown.click();
  }

  async getFeaturedAgentsSection(page: Page) {
    const { getText } = getSelectors(page);
    return getText("Featured agents");
  }

  async getTopAgentsSection(page: Page) {
    const { getText } = getSelectors(page);
    return getText("All Agents");
  }

  async getFeaturedCreatorsSection(page: Page) {
    const { getText } = getSelectors(page);
    return getText("Featured Creators");
  }

  async getFeaturedAgentCards(page: Page) {
    const { getId } = getSelectors(page);
    return getId("featured-store-card");
  }

  async getTopAgentCards(page: Page) {
    const { getId } = getSelectors(page);
    return getId("store-card");
  }

  async getCreatorProfiles(page: Page) {
    const { getId } = getSelectors(page);
    return getId("creator-card");
  }

  async searchAndNavigate(query: string, page: Page) {
    const searchInput = (await this.getSearchInput(page)).first();
    await searchInput.fill(query);
    await searchInput.press("Enter");
  }

  async waitForSearchResults() {
    await this.page.waitForURL("**/marketplace/search**");
  }

  async getFirstFeaturedAgent(page: Page) {
    const { getId } = getSelectors(page);
    const card = getId("featured-store-card").first();
    await card.waitFor({ state: "visible", timeout: 15000 });
    return card;
  }

  async getFirstTopAgent() {
    const card = this.page
      .locator('[data-testid="store-card"]:visible')
      .first();
    await card.waitFor({ state: "visible", timeout: 15000 });
    return card;
  }

  async getFirstCreatorProfile(page: Page) {
    const { getId } = getSelectors(page);
    const card = getId("creator-card").first();
    await card.waitFor({ state: "visible", timeout: 15000 });
    return card;
  }

  async getSearchResultsCount(page: Page) {
    const { getId } = getSelectors(page);
    const storeCards = getId("store-card");
    return await storeCards.count();
  }

  // --- Happy-path flows shared across PR smoke specs ---

  async openRunnableAgent(): Promise<{ path: string }> {
    await this.searchAndOpenAgent(DETERMINISTIC_MARKETPLACE_AGENT_SEARCH);

    await expect(this.page.getByTestId("agent-add-library-button")).toBeVisible(
      {
        timeout: 15000,
      },
    );

    return { path: this.page.url() };
  }

  async openFeaturedAgent(): Promise<void> {
    await this.searchAndOpenAgent(DETERMINISTIC_MARKETPLACE_AGENT_SEARCH);
  }

  private async searchAndOpenAgent(agentName: string): Promise<void> {
    const searchURL = `/marketplace/search?searchTerm=${encodeURIComponent(agentName)}`;

    const agentCard = this.page
      .locator('[data-testid="store-card"]:visible')
      .filter({ hasText: agentName })
      .first();

    for (let attempt = 0; attempt < 3; attempt++) {
      await this.page.goto(searchURL);

      // The cards render from the client's search request, after hydration,
      // so a visible card is ready to click. Never wait for the network to go
      // idle: the sidebar polls, and one slow image would hold it open.
      const visible = await agentCard
        .waitFor({ state: "visible", timeout: 15000 })
        .then(() => true)
        .catch(() => false);

      if (visible) break;

      if (attempt === 2) {
        await expect(agentCard).toBeVisible({ timeout: 15000 });
      }
    }

    await agentCard.click();

    await expect(this.page).toHaveURL(/\/marketplace\/agent\//, {
      timeout: 15000,
    });
    await expect(this.page.getByTestId("agent-title")).toBeVisible({
      timeout: 15000,
    });
  }

  async submitAgentForReview(publishableAgentName: string): Promise<{
    agentTitle: string;
    agentSlug: string;
  }> {
    await this.page.goto("/marketplace");
    await this.page
      .getByRole("button", {
        name: "Publish your workflows",
      })
      .click();

    const publishAgentModal = this.page.getByTestId("publish-agent-modal");
    await expect(publishAgentModal).toBeVisible();
    await expect(
      publishAgentModal.getByText(
        "Pick the saved workflow version you want to send to marketplace review.",
      ),
    ).toBeVisible();

    const publishableAgentCard = publishAgentModal
      .getByTestId("agent-card")
      .filter({ hasText: publishableAgentName })
      .first();
    await expect(publishableAgentCard).toBeVisible({ timeout: 15000 });
    await publishableAgentCard.click();
    await publishAgentModal
      .getByRole("button", { name: "Continue", exact: true })
      .click();

    await expect(
      publishAgentModal.getByText("Write a bit of details about your workflow"),
    ).toBeVisible();

    const suffix = Date.now().toString().slice(-6);
    const agentTitle = `Publish Flow ${suffix}`;
    const agentSlug = `publish-flow-${suffix}`;

    await publishAgentModal.getByLabel("Title").fill(agentTitle);
    await publishAgentModal
      .getByLabel("Tagline")
      .fill("Publish a deterministic marketplace submission");
    await publishAgentModal.getByLabel("Slug").fill(agentSlug);

    await publishAgentModal.getByRole("combobox", { name: "Category" }).click();
    await this.page.getByRole("option", { name: "Operations" }).click();

    // Stub the GCS-backed media upload so the flow is hermetic in CI, then
    // select a file to trigger it. This satisfies the "at least one image is
    // required" rule without a real storage bucket.
    await this.page.route(
      "**/api/internal/store/submissions/media",
      async (route) =>
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify(STUBBED_THUMBNAIL_URL),
        }),
    );
    await publishAgentModal.getByRole("button", { name: /Thumbnails/ }).click();
    await publishAgentModal
      .locator("#image-upload")
      .setInputFiles(THUMBNAIL_FIXTURE_PATH);
    await expect(
      publishAgentModal.getByTestId("thumbnail-remove-0"),
      "uploaded thumbnail should appear before submitting",
    ).toBeVisible({ timeout: 15000 });

    await publishAgentModal
      .getByRole("button", { name: /Experience details/ })
      .click();

    await publishAgentModal
      .getByLabel("Description")
      .fill(
        "A deterministic publish flow for consolidated Playwright coverage.",
      );
    await publishAgentModal
      .getByLabel("YouTube video link")
      .fill("https://www.youtube.com/watch?v=test123");

    const submitButton = publishAgentModal.getByRole("button", {
      name: "Submit for review",
    });
    await expect(submitButton).toBeEnabled();
    await submitButton.click();

    await expect(
      publishAgentModal.getByText("Submission received"),
    ).toBeVisible();
    await expect(
      publishAgentModal.getByTestId("view-progress-button"),
    ).toBeVisible();

    return { agentTitle, agentSlug };
  }

  async waitForDashboardSubmission(agentTitle: string) {
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const submissionRow = this.page
        .getByTestId("submission-row")
        .filter({ hasText: agentTitle })
        .first();

      // A list read from the cache can miss the new submission until its
      // refetch lands, so give the row a moment before reloading.
      if (await showsWithin(submissionRow, 5000)) {
        return submissionRow;
      }

      await this.page.reload();
      await expect(this.page).toHaveURL(/\/settings\/creator-dashboard/);
      await expect(
        this.page.getByRole("heading", {
          name: "Creator dashboard",
          level: 1,
        }),
      ).toBeVisible();
    }

    throw new Error(`Submission row for "${agentTitle}" did not appear`);
  }
}
