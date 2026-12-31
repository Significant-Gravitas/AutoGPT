import { metadata as artifactsMetadata } from "@/app/(platform)/artifacts/layout";
import { metadata as libraryMetadata } from "@/app/(platform)/library/layout";
import { metadata as expertsMetadata } from "@/app/(platform)/experts/layout";
import { metadata as teamsMetadata } from "@/app/(platform)/teams/layout";
import TeamsNotFound from "@/app/(platform)/teams/not-found";
import { PAGE_TITLES } from "@/playwright/journeys/route-table";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { tabTitle } from "@/tests/integrations/tab-title";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, test } from "vitest";
import { OrganizationTabTitle } from "./OrganizationTabTitle";

const THEIRS = { ...PERSONAL, id: "org-theirs", name: "Priya's organization" };

function openIn(orgID: string) {
  useOrgTeamStore.setState({
    activeOrgID: orgID,
    personalOrgID: PERSONAL.id,
    orgs: [PERSONAL, THEIRS, ACME],
  });
}

beforeEach(() => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  useOrgTeamStore.setState({
    activeOrgID: null,
    personalOrgID: null,
    orgs: [],
  });
});

test("the tab says which organization the page shows", async () => {
  openIn(ACME.id);
  render(<OrganizationTabTitle page="Workflows" otherwise="Library" />);

  await waitFor(() =>
    expect(tabTitle()).toBe("Workflows · Acme – AutoGPT Platform"),
  );
});

test("somebody else's personal organization is named too", async () => {
  openIn(THEIRS.id);
  render(<OrganizationTabTitle page="Workflows" otherwise="Library" />);

  await waitFor(() =>
    expect(tabTitle()).toBe(
      "Workflows · Priya's organization – AutoGPT Platform",
    ),
  );
});

test("with organizations off no organization is named, whatever was open", async () => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
  openIn(ACME.id);
  render(<OrganizationTabTitle page="Workflows" otherwise="Library" />);

  await waitFor(() => expect(tabTitle()).toBe("Library – AutoGPT Platform"));
});

// The titles the route crawl checks for.
test.each([
  ["/library", "Workflows", "Library"],
  ["/artifacts", "Files", "Files"],
])("%s keeps its title in your own place", async (route, page, otherwise) => {
  openIn(PERSONAL.id);
  render(<OrganizationTabTitle page={page} otherwise={otherwise} />);

  await waitFor(() => expect(tabTitle()).toBe(PAGE_TITLES[route]));
});

test("a page without a title of its own has the site's", async () => {
  openIn(PERSONAL.id);
  render(<OrganizationTabTitle page="Experts" />);

  await waitFor(() => expect(tabTitle()).toBe("AutoGPT Platform"));
});

test("an account without the team pages reads the site's name in the tab, not the error", async () => {
  openIn(ACME.id);
  render(<TeamsNotFound />);

  expect(screen.getByText("This page could not be found.")).toBeDefined();
  await waitFor(() => expect(tabTitle()).toBe("AutoGPT Platform"));
});

test.each([
  ["/library", libraryMetadata],
  ["/artifacts", artifactsMetadata],
  ["/experts", expertsMetadata],
  ["/teams", teamsMetadata],
])("Next gives %s no title to race it", (_route, metadata) => {
  expect(metadata.title).toBeNull();
});
