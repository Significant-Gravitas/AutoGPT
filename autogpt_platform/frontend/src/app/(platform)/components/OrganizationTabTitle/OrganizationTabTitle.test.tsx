import { metadata as artifactsMetadata } from "@/app/(platform)/artifacts/layout";
import { metadata as libraryMetadata } from "@/app/(platform)/library/layout";
import { metadata as expertsMetadata } from "@/app/(platform)/experts/layout";
import { metadata as teamsMetadata } from "@/app/(platform)/teams/layout";
import TeamsNotFound from "@/app/(platform)/teams/not-found";
import { PAGE_TITLES } from "@/playwright/journeys/route-table";
import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { afterEach, expect, test } from "vitest";
import { OrganizationTabTitle } from "./OrganizationTabTitle";

function openIn(orgID: string) {
  useOrgTeamStore.setState({ activeOrgID: orgID, orgs: [PERSONAL, ACME] });
}

afterEach(() => useOrgTeamStore.setState({ activeOrgID: null, orgs: [] }));

test("the tab says which organization the page shows", async () => {
  openIn(ACME.id);
  render(<OrganizationTabTitle page="Workflows" otherwise="Library" />);

  await waitFor(() =>
    expect(document.title).toBe("Workflows · Acme – AutoGPT Platform"),
  );
});

// The titles the route crawl checks for.
test.each([
  ["/library", "Workflows", "Library"],
  ["/artifacts", "Files", "Files"],
])("%s keeps its title in your own place", async (route, page, otherwise) => {
  openIn(PERSONAL.id);
  render(<OrganizationTabTitle page={page} otherwise={otherwise} />);

  await waitFor(() => expect(document.title).toBe(PAGE_TITLES[route]));
});

test("a page without a title of its own has the site's", async () => {
  openIn(PERSONAL.id);
  render(<OrganizationTabTitle page="Experts" />);

  await waitFor(() => expect(document.title).toBe("AutoGPT Platform"));
});

test("an account without the team pages reads the site's name in the tab, not the error", async () => {
  openIn(PERSONAL.id);
  render(<TeamsNotFound />);

  expect(screen.getByText("This page could not be found.")).toBeDefined();
  await waitFor(() => expect(document.title).toBe("AutoGPT Platform"));
});

test.each([
  ["/library", libraryMetadata],
  ["/artifacts", artifactsMetadata],
  ["/experts", expertsMetadata],
  ["/teams", teamsMetadata],
])("Next gives %s no title to race it", (_route, metadata) => {
  expect(metadata.title).toBeNull();
});
