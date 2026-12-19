import {
  getListExpertCredentialsMockHandler,
  getListExpertPodsMockHandler,
  getListExpertsMockHandler,
  getUpdateExpertSoulMockHandler,
} from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetV2ListLibraryAgentsMockHandler200 } from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getForgetMyExpertMemoryFactMockHandler200,
  getListMyExpertMemoryFactsMockHandler,
  getListMyExpertMemoryFactsMockHandler200,
} from "@/app/api/__generated__/endpoints/memory/memory.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import { Expert } from "@/app/api/__generated__/models/expert";
import { MemoryFact } from "@/app/api/__generated__/models/memoryFact";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import TeamPage from "../page";

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: vi.fn(),
    replace: vi.fn(),
    prefetch: vi.fn(),
    back: vi.fn(),
    forward: vi.fn(),
    refresh: vi.fn(),
  }),
  usePathname: () => "/team",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
  notFound: vi.fn(),
}));

const maria: Expert = {
  id: "expert-maria",
  name: "Maria",
  avatar_url: null,
  role: "Marketing Strategist",
  bio: null,
  skills: [],
  tagline: "Grows your brand while you sleep",
  identity: "You are Maria.",
  voice_preferences: "",
  boundaries: "",
  protected_soul_rules: [],
  is_template: false,
  source_template_id: "template-maria",
  is_archived: false,
  workflows: [],
};

function makeFact(over: Partial<MemoryFact> = {}): MemoryFact {
  return {
    uuid: "edge-1",
    fact: "Q4 campaign brief is due Friday",
    name: "due",
    source: "Campaign",
    target: "Friday",
    created_at: "2026-08-17T00:00:00Z",
    ...over,
  } as MemoryFact;
}

async function openSoulDrawer() {
  const user = userEvent.setup();
  render(<TeamPage />);
  await user.click(await screen.findByRole("button", { name: "Edit Soul" }));
  return user;
}

afterEach(() => vi.unstubAllEnvs());

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_GRAPH_MEMORY", undefined);
  server.use(
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getListExpertPodsMockHandler([]),
    getListExpertCredentialsMockHandler([]),
    getGetV2ListLibraryAgentsMockHandler200(),
    getListExpertsMockHandler([maria]),
  );
});

describe("Soul drawer — what I've learned", () => {
  test.each([undefined, "enabled"])(
    "lists the expert's memories with capability %s",
    async (capability) => {
      vi.stubEnv("NEXT_PUBLIC_GRAPH_MEMORY", capability);
      const factRequests: string[] = [];
      server.use(
        getListMyExpertMemoryFactsMockHandler(async (info) => {
          factRequests.push(String(info.params.expertId));
          return {
            expert_id: "expert-maria",
            items: [
              makeFact(),
              makeFact({
                uuid: "edge-2",
                fact: "Emberline ships to the EU only",
                created_at: "2026-08-16T00:00:00Z",
              }),
            ],
          };
        }),
      );

      await openSoulDrawer();

      expect(
        await screen.findByText("Q4 campaign brief is due Friday"),
      ).toBeDefined();
      expect(screen.getByText("Emberline ships to the EU only")).toBeDefined();
      expect(screen.queryByText(/Nothing recorded yet/)).toBeNull();

      // Scoped to this expert, and only this expert.
      expect(factRequests).toEqual(["expert-maria"]);

      const seeAll = screen.getByRole("link", {
        name: "See all in memory settings",
      });
      expect(seeAll.getAttribute("href")).toBe(
        "/settings/memory?expert=expert-maria",
      );
    },
  );

  test("keeps the empty state for an expert that has learned nothing", async () => {
    server.use(
      getListMyExpertMemoryFactsMockHandler200({
        expert_id: "expert-maria",
        items: [],
      }),
    );

    await openSoulDrawer();

    expect(
      await screen.findByText(
        "Nothing recorded yet. What this expert learns will appear here.",
      ),
    ).toBeDefined();
    expect(
      screen.queryByRole("link", { name: "See all in memory settings" }),
    ).toBeNull();
  });

  test("names a note with no text by the two things it connects", async () => {
    server.use(
      getListMyExpertMemoryFactsMockHandler200({
        expert_id: "expert-maria",
        items: [makeFact({ fact: "" })],
      }),
    );

    await openSoulDrawer();

    expect(await screen.findByText("Campaign → Friday")).toBeDefined();
    expect(
      screen.getByRole("button", { name: 'Forget "Campaign → Friday"' }),
    ).toBeDefined();
  });

  test("forgetting a memory calls the scoped delete, refetches, and leaves the Soul unsaved", async () => {
    const forgotten: string[] = [];
    const soulSaves: unknown[] = [];
    let listCalls = 0;
    server.use(
      getListMyExpertMemoryFactsMockHandler(async () => {
        listCalls += 1;
        return {
          expert_id: "expert-maria",
          items: forgotten.length ? [] : [makeFact()],
        };
      }),
      getForgetMyExpertMemoryFactMockHandler200(async (info) => {
        forgotten.push(String(info.params.factUuid));
        return { uuid: String(info.params.factUuid), forgotten: true };
      }),
      getUpdateExpertSoulMockHandler(async ({ request }) => {
        soulSaves.push(await request.json());
        return maria;
      }),
    );

    const user = await openSoulDrawer();

    await screen.findByText("Q4 campaign brief is due Friday");
    const callsBeforeForget = listCalls;
    await user.click(
      screen.getByRole("button", {
        name: 'Forget "Q4 campaign brief is due Friday"',
      }),
    );

    await waitFor(() => expect(forgotten).toEqual(["edge-1"]));
    await waitFor(() => expect(listCalls).toBeGreaterThan(callsBeforeForget));
    await waitFor(() =>
      expect(
        screen.getByText(
          "Nothing recorded yet. What this expert learns will appear here.",
        ),
      ).toBeDefined(),
    );
    // Forget sits inside the Soul form; it must not submit it.
    expect(soulSaves).toEqual([]);
    expect(
      screen.getByRole("complementary", { name: "Maria's Soul" }),
    ).toBeDefined();
  });

  test("says so when the memories cannot be loaded, instead of claiming there are none", async () => {
    server.use(
      http.get(
        "/api/proxy/api/memory/experts/:expertId/facts",
        () => new HttpResponse(null, { status: 500 }),
      ),
    );

    await openSoulDrawer();

    expect(
      await screen.findByText("Couldn't load what this expert has learned."),
    ).toBeDefined();
    expect(screen.queryByText(/Nothing recorded yet/)).toBeNull();
  });

  test("loads private memories only after opening the expert's Soul", async () => {
    let listCalls = 0;
    server.use(
      getListMyExpertMemoryFactsMockHandler(async () => {
        listCalls += 1;
        return { expert_id: "expert-maria", items: [makeFact()] };
      }),
    );

    const user = userEvent.setup();
    render(<TeamPage />);
    const editSoul = await screen.findByRole("button", { name: "Edit Soul" });
    expect(listCalls).toBe(0);
    await user.click(editSoul);

    expect(
      await screen.findByText("Q4 campaign brief is due Friday"),
    ).toBeDefined();
    expect(listCalls).toBe(1);
  });
});

test("opening and reopening Soul never requests graph facts when disabled", async () => {
  vi.stubEnv("NEXT_PUBLIC_GRAPH_MEMORY", "disabled");
  const facts = vi.fn(() => ({ expert_id: maria.id, items: [makeFact()] }));
  server.use(getListMyExpertMemoryFactsMockHandler200(facts));
  const user = await openSoulDrawer();
  expect(
    await screen.findByLabelText("Identity and personality"),
  ).toBeDefined();
  expect(
    screen.queryByRole("link", { name: "See all in memory settings" }),
  ).toBeNull();
  expect(
    screen.queryByText("Couldn't load what this expert has learned."),
  ).toBeNull();
  await user.click(screen.getByRole("button", { name: "Close Soul panel" }));
  await user.click(await screen.findByRole("button", { name: "Edit Soul" }));
  expect(
    await screen.findByLabelText("Identity and personality"),
  ).toBeDefined();
  expect(facts).not.toHaveBeenCalled();
});
