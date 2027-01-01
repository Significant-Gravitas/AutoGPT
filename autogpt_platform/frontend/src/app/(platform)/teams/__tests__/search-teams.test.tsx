import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";

import {
  GRACE,
  NICHOLAS,
  serveTeam,
  signInAs,
  signOut,
} from "../[teamId]/__tests__/place";
import AllTeamsPage from "../page";
import { DESIGN, GENERAL, OPS, SECRET } from "./fixtures";

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
    usePathname: () => "/teams",
    useSearchParams: () => new URLSearchParams(),
  };
});

const MORE = ["Events", "Legal", "People", "Support"].map((name) => ({
  ...OPS,
  id: `team-${name}`,
  name,
  description: name === "People" ? "Hiring and reviews" : null,
}));
const EIGHT = [GENERAL, DESIGN, OPS, SECRET, ...MORE];

function openPage(teams: TeamResponse[]) {
  server.use(
    http.get("/api/proxy/api/orgs/:orgId/workspaces", () =>
      HttpResponse.json(teams),
    ),
  );
  render(<AllTeamsPage />);
}

/** The teams on screen, by group, each group with the count beside it. */
function shown() {
  return screen.queryAllByRole("region").map((region) => [
    `${region.getAttribute("aria-label")} ${within(region).getAllByText(/^\d+$/)[0].textContent}`,
    ...within(region)
      .getAllByRole("listitem")
      .map((row) => row.getAttribute("aria-label")),
  ]);
}

beforeEach(() => {
  signInAs(NICHOLAS);
  serveTeam();
});

afterEach(signOut);

describe("Searching All teams", () => {
  it("starts with more than seven teams", async () => {
    openPage(EIGHT.slice(0, 7));

    await screen.findByRole("region", { name: "Your teams" });
    expect(screen.queryByRole("searchbox")).toBeNull();
  });

  it("finds teams by name and by what they are for, and counts what it shows", async () => {
    openPage(EIGHT);
    const search = await screen.findByRole("searchbox", {
      name: "Search teams",
    });

    await userEvent.type(search, "hiring");
    expect(shown()).toEqual([["Teams you can join 1", "People"]]);

    await userEvent.clear(search);
    await userEvent.type(search, "EVERYONE at acme");
    expect(shown()).toEqual([["Your teams 1", "General"]]);

    await userEvent.clear(search);
    await userEvent.type(search, "e");
    expect(shown().map(([title]) => title)).toEqual([
      "Your teams 2",
      "Teams you can join 3",
      "Private teams you're not in 1",
    ]);
    expect(await screen.findByText("12 members · 8 teams")).toBeDefined();
  });

  it("offers someone who can make teams the one they looked for", async () => {
    openPage(EIGHT);
    await userEvent.type(await screen.findByRole("searchbox"), " marketing ");

    expect(screen.getByText("No team matches “marketing”")).toBeDefined();
    expect(shown()).toEqual([]);
    expect(await screen.findByText("It doesn't exist yet.")).toBeDefined();
    await userEvent.click(
      screen.getByRole("button", { name: "New team “Marketing”" }),
    );

    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByLabelText<HTMLInputElement>("Name").value).toBe(
      "Marketing",
    );
    await userEvent.click(dialog.getByRole("button", { name: "Cancel" }));
    await userEvent.click(
      await screen.findByRole("button", { name: "New team" }),
    );
    expect(
      within(
        await screen.findByRole("dialog"),
      ).getByLabelText<HTMLInputElement>("Name").value,
    ).toBe("");
  });

  it("never offers a name that is longer than a name may be", async () => {
    openPage(EIGHT);
    const typed = `ß${"a".repeat(99)}`;
    await userEvent.click(await screen.findByRole("searchbox"));
    await userEvent.paste(typed);

    expect(await screen.findByText("It doesn't exist yet.")).toBeDefined();
    const [, offered] = screen.getAllByRole("button", { name: "New team" });
    await userEvent.click(offered);
    const dialog = within(await screen.findByRole("dialog"));
    expect(dialog.getByLabelText<HTMLInputElement>("Name").value).toBe(typed);
  });

  it("tells everyone else who to ask", async () => {
    signInAs(GRACE);
    openPage(EIGHT);
    await userEvent.type(await screen.findByRole("searchbox"), "marketing");

    expect(
      await screen.findByText(
        "It may be private, or not exist yet. Nicholas or Elena can tell you, and can start one.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^New team/ })).toBeNull();
    await userEvent.click(
      screen.getByRole("button", { name: "Show all teams" }),
    );
    expect(shown()[0]).toEqual(["Your teams 2", "General", "Design"]);
  });
});

describe("Every open team joined", () => {
  it("says so where the teams to join would be", async () => {
    openPage([GENERAL, DESIGN, SECRET]);

    expect(
      await screen.findByText("You're in every team you can join."),
    ).toBeDefined();
    expect(shown().map(([title]) => title)).toEqual([
      "Your teams 2",
      "Private teams you're not in 1",
    ]);
  });

  it.each([
    ["with a team left to join", [GENERAL, DESIGN, OPS]],
    ["with only General", [GENERAL]],
  ])("says nothing %s", async (_when, teams) => {
    openPage(teams);

    await screen.findByRole("listitem", { name: "General" });
    expect(screen.queryByText("You're in every team you can join.")).toBeNull();
  });
});
