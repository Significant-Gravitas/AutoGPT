import { useOrgTeamStore } from "@/services/org-team/store";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { render, screen } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { LibrarySearchBar } from "../components/LibrarySearchBar/LibrarySearchBar";

const THEIRS = { ...PERSONAL, id: "org-theirs", name: "Priya's organization" };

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

test.each([
  ["an organization", ACME, "Search workflows in Acme"],
  [
    "somebody else's personal organization",
    THEIRS,
    "Search workflows in Priya's organization",
  ],
  ["your own place", PERSONAL, "Search workflows"],
])("the search box says where it searches, in %s", (_, { id }, words) => {
  useOrgTeamStore.setState({
    activeOrgID: id,
    personalOrgID: PERSONAL.id,
    orgs: [PERSONAL, THEIRS, ACME],
  });
  render(<LibrarySearchBar setSearchTerm={vi.fn()} />);

  expect(screen.getByPlaceholderText(words)).toBeDefined();
});

test("with organizations off it names none, whatever was open", () => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    personalOrgID: PERSONAL.id,
    orgs: [PERSONAL, ACME],
  });
  render(<LibrarySearchBar setSearchTerm={vi.fn()} />);

  expect(screen.getByPlaceholderText("Search workflows")).toBeDefined();
});
