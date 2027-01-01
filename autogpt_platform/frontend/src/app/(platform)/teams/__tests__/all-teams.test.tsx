import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getGetV2ListWorkspacesMockHandler,
  getPostV2SelfJoinOpenWorkspaceMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { tabTitle } from "@/tests/integrations/tab-title";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import AllTeamsPage from "../page";
import {
  DESIGN,
  GENERAL,
  OPS,
  ORG_ID,
  ORG_NAME,
  SECRET,
  openCompany,
  withAdmins,
} from "./fixtures";

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
    usePathname: () => "/teams",
    useSearchParams: () => new URLSearchParams(),
    notFound: () => {
      throw new Error("NEXT_NOT_FOUND");
    },
  };
});

function listTeams(respond: () => TeamResponse[]) {
  const asked: URLSearchParams[] = [];
  server.use(
    getGetV2ListWorkspacesMockHandler(({ request }) => {
      asked.push(new URL(request.url).searchParams);
      return respond();
    }),
  );
  return asked;
}

function section(name: string) {
  return screen.findByRole("region", { name });
}

function row(container: HTMLElement, name: string) {
  return within(container).getByRole("listitem", { name });
}

beforeEach(() => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  openCompany();
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("All teams", () => {
  it("shows a member their teams and the open ones, without admins or totals", async () => {
    const asked = listTeams(() => [GENERAL, DESIGN, OPS]);

    render(<AllTeamsPage />);

    const own = await section("Your teams");
    expect(row(own, "General")).toBeDefined();
    expect(row(own, "Design")).toBeDefined();
    const others = await section("Other teams");
    const ops = row(others, "Ops");
    expect(within(ops).getByRole("button", { name: "Join" })).toBeDefined();
    expect(
      within(row(own, "Design")).getByRole("link", { name: "Open" }),
    ).toBeDefined();
    expect(screen.queryByText("Team admins")).toBeNull();
    expect(screen.queryByText("Private teams")).toBeNull();
    expect(asked.at(-1)?.get("detail")).toBe("full");
  });

  it("shows an owner every team with totals, each team's admins, and no Join on a private team", async () => {
    listTeams(() => withAdmins([GENERAL, DESIGN, OPS, SECRET]));

    render(<AllTeamsPage />);

    const others = await section("Other teams");
    const secret = row(others, "Secret");
    expect(within(secret).getByText("Priya")).toBeDefined();
    expect(within(secret).queryByRole("button", { name: "Join" })).toBeNull();
    expect(screen.getAllByText("Team admins").length).toBeGreaterThan(0);
    const totals = screen.getByText("Private teams").closest("div");
    expect(within(totals as HTMLElement).getByText("1")).toBeDefined();
    const teams = screen.getByText("Teams").closest("div");
    expect(within(teams as HTMLElement).getByText("4")).toBeDefined();
  });

  it("joins an open team and moves it to the person's teams", async () => {
    let joined = false;
    listTeams(() => [GENERAL, DESIGN, { ...OPS, is_member: joined }]);
    server.use(
      getPostV2SelfJoinOpenWorkspaceMockHandler(() => {
        joined = true;
        return { ...OPS, is_member: true };
      }),
    );

    render(<AllTeamsPage />);
    const others = await section("Other teams");
    await userEvent.click(
      within(row(others, "Ops")).getByRole("button", { name: "Join" }),
    );

    const own = await section("Your teams");
    expect(
      await within(own).findByRole("listitem", { name: "Ops" }),
    ).toBeDefined();
    await waitFor(() =>
      expect(useOrgTeamStore.getState().teams.map((each) => each.id)).toContain(
        OPS.id,
      ),
    );
  });
});

describe("All teams while the workspace loads", () => {
  it("already names its tab", async () => {
    openCompany();
    useOrgTeamStore.setState({ isLoaded: false });
    render(<AllTeamsPage />);

    await waitFor(() =>
      expect(tabTitle()).toBe(`All teams · ${ORG_NAME} – AutoGPT Platform`),
    );
  });
});

describe("All teams outside a company", () => {
  it("is not found with organizations off", () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    const asked = listTeams(() => [GENERAL]);

    expect(() => render(<AllTeamsPage />)).toThrow("NEXT_NOT_FOUND");
    expect(asked).toHaveLength(0);
  });

  it("is not found in somebody else's personal organization", () => {
    openCompany(true);
    useOrgTeamStore.setState({ personalOrgID: "org-own" });
    const asked = listTeams(() => [GENERAL]);

    expect(() => render(<AllTeamsPage />)).toThrow("NEXT_NOT_FOUND");
    expect(asked).toHaveLength(0);
    expect(useOrgTeamStore.getState().activeOrgID).toBe(ORG_ID);
  });
});
