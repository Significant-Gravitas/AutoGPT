import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { getGetV2ListWorkspacesQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { ImpersonationState } from "@/lib/impersonation";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL, ORG_ID, openCompany } from "../../__tests__/fixtures";
import TeamPlacePage from "../page";

const route = vi.hoisted(() => ({ search: "", replace: vi.fn() }));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ teamId: "team-marketing" }),
  useRouter: () => ({
    push: vi.fn(),
    replace: route.replace,
    prefetch: vi.fn(),
  }),
  usePathname: () => "/teams/team-marketing",
  useSearchParams: () => new URLSearchParams(route.search),
}));

const NORTHWIND = "org-northwind";
const MARKETING: TeamResponse = {
  ...DESIGN,
  id: "team-marketing",
  name: "Marketing",
  org_id: NORTHWIND,
};
const NOT_AVAILABLE = "This team isn't available to you";

// Acme is open, and the person is in Northwind too. Somebody else's personal
// organization is in their list as well: it has no teams to look for.
function inAcme({ isInNorthwind = true } = {}) {
  openCompany();
  const { orgs } = useOrgTeamStore.getState();
  const [acme] = orgs;
  useOrgTeamStore.setState({
    personalOrgID: "org-own",
    orgs: [
      { ...acme, id: "org-own", name: "sam", isPersonal: true, memberCount: 1 },
      { ...acme, id: "org-theirs", name: "Priya", isPersonal: true },
      acme,
      ...(isInNorthwind
        ? [{ ...acme, id: NORTHWIND, name: "Northwind", memberCount: 7 }]
        : []),
    ],
  });
}

let asked: string[];

// What each organization lists for the person. Acme doesn't have the team.
function northwindLists(answer: () => Response) {
  server.use(
    http.get("*/api/orgs/:orgId/workspaces", ({ params }) => {
      asked.push(`${params.orgId}'s teams`);
      return params.orgId === NORTHWIND
        ? answer()
        : HttpResponse.json([GENERAL]);
    }),
    http.get("*/api/orgs/:orgId/workspaces/:teamId", ({ params }) => {
      asked.push(`${params.orgId} for ${params.teamId}`);
      return HttpResponse.json({ detail: "Not found" }, { status: 404 });
    }),
  );
}

function retriesAtOnce() {
  return new QueryClient({
    defaultOptions: { queries: { retry: false, retryDelay: 0 } },
  });
}

beforeEach(() => {
  asked = [];
  route.search = "";
  route.replace.mockClear();
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  window.history.replaceState(null, "", "/teams/team-marketing");
  useAuthStore.setState({
    user: { id: "user-sam", email: "sam@acme.com", user_metadata: {} },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  server.use(getGetV2ListOrganizationMembersMockHandler([]));
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  useAuthStore.setState({ user: null, hasLoadedUser: false });
  window.history.replaceState(null, "", "/");
});

test("a team of another organization says where it is, and opens there on the same tab", async () => {
  route.search = "tab=members";
  inAcme();
  northwindLists(() => HttpResponse.json([MARKETING]));
  render(
    <>
      <TeamPlacePage />
      <Toaster />
    </>,
  );

  expect(
    await screen.findByRole("heading", {
      name: "Marketing is a team in Northwind",
    }),
  ).toBeDefined();
  expect(
    screen.getByText("You're in Acme, so it can't open here."),
  ).toBeDefined();
  expect(screen.getByText("Signed in as sam@acme.com, in Acme.")).toBeDefined();
  expect(screen.queryByText(NOT_AVAILABLE)).toBeNull();

  await userEvent.click(
    screen.getByRole("button", {
      name: "Switch to Northwind and open Marketing",
    }),
  );
  expect(route.replace).toHaveBeenCalledWith(
    "/teams/team-marketing?tab=members",
  );
  expect(useOrgTeamStore.getState().activeOrgID).toBe(NORTHWIND);
  // What the provider does once it is open.
  act(() => useOrgTeamStore.setState({ isLoaded: true }));
  expect(await screen.findByText("You're in Northwind now")).toBeDefined();
});

test("the staff's own address stays off the page while they act as somebody else", async () => {
  vi.spyOn(ImpersonationState, "get").mockReturnValue("user-other");
  inAcme();
  northwindLists(() => HttpResponse.json([MARKETING]));
  render(<TeamPlacePage />);

  expect(await screen.findByText("You're in Acme.")).toBeDefined();
  expect(screen.getByRole("link", { name: "Go to Home" })).toBeDefined();
  expect(screen.queryByText(/sam@acme\.com/)).toBeNull();
});

test("somebody added to the team since the list was read is told where it is, and never that it isn't available", async () => {
  inAcme();
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
  queryClient.setQueryData(getGetV2ListWorkspacesQueryKey(NORTHWIND), {
    status: 200,
    data: [{ ...GENERAL, org_id: NORTHWIND }],
    headers: new Headers(),
  });
  let answer = () => {};
  const held = new Promise<void>((resolve) => (answer = resolve));
  northwindLists(() => HttpResponse.json([MARKETING]));
  server.use(
    http.get(`*/api/orgs/${NORTHWIND}/workspaces`, async () => {
      asked.push("Northwind again");
      await held;
      return HttpResponse.json([MARKETING]);
    }),
  );
  render(<TeamPlacePage />, { queryClient });

  try {
    await waitFor(() => expect(asked).toContain("Northwind again"));
    expect(screen.queryByText(NOT_AVAILABLE)).toBeNull();
  } finally {
    answer();
  }

  expect(
    await screen.findByRole("heading", {
      name: "Marketing is a team in Northwind",
    }),
  ).toBeDefined();
});

// So reads a private team they may not see: it is in no list they are given.
test("a team that no other organization lists isn't available, and is asked for by its id in the open one alone", async () => {
  inAcme();
  northwindLists(() => HttpResponse.json([{ ...GENERAL, org_id: NORTHWIND }]));
  render(<TeamPlacePage />);

  expect(await screen.findByText(NOT_AVAILABLE)).toBeDefined();
  expect(screen.getByRole("link", { name: "All teams" })).toBeDefined();
  expect(asked).toContain(`${NORTHWIND}'s teams`);
  expect(asked.filter((each) => each.includes(" for "))).toEqual([
    `${ORG_ID} for team-marketing`,
  ]);
  expect(asked).not.toContain("org-theirs's teams");
});

test("somebody in no other organization reads at once that it isn't available", async () => {
  inAcme({ isInNorthwind: false });
  northwindLists(() => HttpResponse.json([]));
  render(<TeamPlacePage />);

  expect(await screen.findByText(NOT_AVAILABLE)).toBeDefined();
});

test("offers to try again when the other organization can't answer", async () => {
  inAcme();
  let isDown = true;
  northwindLists(() =>
    isDown
      ? HttpResponse.json({ detail: "error" }, { status: 503 })
      : HttpResponse.json([MARKETING]),
  );
  render(<TeamPlacePage />, { queryClient: retriesAtOnce() });

  const again = await screen.findByRole("button", { name: "Try Again" });
  expect(screen.queryByText(NOT_AVAILABLE)).toBeNull();
  isDown = false;
  await userEvent.click(again);

  expect(
    await screen.findByRole("heading", {
      name: "Marketing is a team in Northwind",
    }),
  ).toBeDefined();
});

test("one organization that can't answer is enough not to say that the team isn't available", async () => {
  inAcme();
  useOrgTeamStore.setState(({ orgs }) => ({
    orgs: [...orgs, { ...orgs[2], id: "org-globex", name: "Globex" }],
  }));
  northwindLists(() => HttpResponse.json([{ ...GENERAL, org_id: NORTHWIND }]));
  let isDown = true;
  server.use(
    http.get("*/api/orgs/org-globex/workspaces", () =>
      isDown
        ? HttpResponse.json({ detail: "error" }, { status: 503 })
        : HttpResponse.json([{ ...GENERAL, org_id: "org-globex" }]),
    ),
  );
  render(<TeamPlacePage />, { queryClient: retriesAtOnce() });

  const again = await screen.findByRole("button", { name: "Try Again" });
  expect(screen.getByText("We couldn't load this team.")).toBeDefined();
  expect(screen.queryByText(NOT_AVAILABLE)).toBeNull();
  // Only once every one of them has answered is it known.
  isDown = false;
  await userEvent.click(again);

  expect(await screen.findByText(NOT_AVAILABLE)).toBeDefined();
});
