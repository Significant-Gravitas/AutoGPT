import { getListExpertSetupItemsMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspaceMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import { getGetV1ListExecutionSchedulesForAUserMockHandler } from "@/app/api/__generated__/endpoints/schedules/schedules.msw";
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { server } from "@/mocks/mock-server";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { forgetKeptSouls } from "@/services/experts/kept-souls";
import { useOrgTeamStore } from "@/services/org-team/store";
import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
} from "vitest";
import ExpertsPage from "../page";

const WAITING = "Edit Soul. Your changes aren't saved yet.";
const HERE = "Your changes are still here. They aren't saved yet.";
const LINE = /^Your changes to .* Soul aren't saved/;

const SOUL = {
  avatar_url: null,
  role: "Marketing",
  job_title: null,
  tagline: "",
  bio: "",
  categories: [],
  identity: "You find what matters.",
  voice_preferences: "Plain.",
  boundaries: "Ask first.",
  workflows: [],
  source_template_id: null,
};

function ownExpert(name: string): Expert {
  return {
    ...SOUL,
    id: `own-${name}`,
    name,
    skills: [],
    protected_soul_rules: [],
    is_template: false,
    is_archived: false,
  };
}

const TEAM_EXPERT: TeamExpert = {
  ...SOUL,
  id: "team-Robin",
  name: "Robin",
  organization_id: "org-acme",
  team_id: "design",
  created_at: new Date("2026-12-01T00:00:00Z"),
  created_by_user_id: "nadia",
  color: "",
  budgets: null,
  connected_providers: [],
  autopilot_mode: null,
  paused_at: null,
  setup_status: "ready",
  setup_failures: [],
  soul_version: "v1",
};

const MANAGER = {
  access: "team_admin",
  can_manage: true,
  can_stop: true,
  can_chat: false,
};

function renderPage(queryClient?: QueryClient) {
  return render(
    <NuqsTestingAdapter hasMemory>
      <ExpertsPage />
    </NuqsTestingAdapter>,
    { queryClient },
  );
}

/** The card's parts: its link goes to the expert, its pencil opens the Soul. */
async function findCard(name: string) {
  const link = await screen.findByRole("link", { name: `View ${name}` });
  return within(link.parentElement!);
}

function identity() {
  return screen.getByRole<HTMLTextAreaElement>("textbox", {
    name: "Identity and personality",
  });
}

async function type(name: string, text: string) {
  const card = await findCard(name);
  await userEvent.click(card.getByRole("button", { name: /^Edit Soul/ }));
  await screen.findByRole("complementary", { name: `${name}'s Soul` });
  await userEvent.clear(identity());
  await userEvent.type(identity(), text);
}

let asked: string[];
// As they are by now, which the lists don't know.
let saved: Record<string, string>;
let isListNew: boolean;

beforeEach(() => {
  asked = [];
  saved = {};
  isListNew = false;
  window.localStorage.clear();
  openCompany();
  useOrgTeamStore.setState({
    teams: ["General", "Design"].map((name) => ({
      id: name.toLowerCase(),
      name,
      slug: null,
      isDefault: name === "General",
      joinPolicy: "OPEN",
      orgId: "org-acme",
      memberCount: 4,
    })),
    listedTeamIDs: [],
  });
  setLastUsedTeam("org-acme", "design");
  server.use(
    http.get("*/api/experts", () => {
      asked.push("yours");
      return HttpResponse.json(
        ["Maria", "Zara"].map((name) => ({
          ...ownExpert(name),
          identity: (isListNew && saved[name]) || SOUL.identity,
        })),
      );
    }),
    ...["Maria", "Zara"].map((name) =>
      http.get(`*/api/experts/own-${name}`, () => {
        asked.push(name);
        return HttpResponse.json({
          ...ownExpert(name),
          identity: saved[name] ?? SOUL.identity,
        });
      }),
    ),
    http.get("*/api/orgs/org-acme/workspaces/design/experts/team-Robin", () => {
      asked.push("Robin");
      return HttpResponse.json({
        expert: { ...TEAM_EXPERT, identity: saved.Robin ?? SOUL.identity },
        permissions: MANAGER,
      });
    }),
    getListExpertSetupItemsMockHandler([]),
    getGetV1ListExecutionSchedulesForAUserMockHandler([]),
    getGetPlatformConfigMockHandler({ payment_enabled: false }),
    getGetV2ListOrganizationMembersMockHandler([]),
    getGetV2ListWorkspaceMembersMockHandler([]),
    http.get("*/api/chat/sessions", () =>
      HttpResponse.json({ sessions: [], total: 0 }),
    ),
    http.get("*/api/orgs/org-acme/workspaces/design/experts", () => {
      asked.push("the team's");
      return HttpResponse.json({
        experts: [
          {
            ...TEAM_EXPERT,
            identity: (isListNew && saved.Robin) || SOUL.identity,
          },
        ],
        permissions: MANAGER,
      });
    }),
  );
});

afterEach(() => {
  forgetKeptSouls();
  leaveCompany();
});

describe("Text in a Soul that isn't saved, on the Experts page", () => {
  it("waits for each expert by itself, one's own and a team's", async () => {
    renderPage();
    await type("Maria", "Crisp.");
    // The panel is open, so nothing has to be said on the card.
    expect(
      (await findCard("Maria")).queryByRole("button", { name: WAITING }),
    ).toBeNull();
    await type("Robin", "Bold.");

    const maria = await findCard("Maria");
    await userEvent.click(maria.getByRole("button", { name: WAITING }));
    expect(identity().value).toBe("Crisp.");
    expect(screen.getByText(HERE)).toBeDefined();
    expect(
      (await findCard("Zara")).getByRole("button", { name: "Edit Soul" }),
    ).toBeDefined();

    const robin = await findCard("Robin");
    await userEvent.click(robin.getByRole("button", { name: WAITING }));
    expect(identity().value).toBe("Bold.");
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(
      await robin.findByRole("button", { name: "Edit Soul" }),
    ).toBeDefined();
    // Another one's stays.
    expect(maria.getByRole("button", { name: WAITING })).toBeDefined();
  });

  it("leaves the keyboard on the pencil", async () => {
    renderPage();
    await type("Maria", "Crisp.");
    await userEvent.click(
      screen.getByRole("button", { name: "Close Soul panel" }),
    );
    const card = await findCard("Maria");
    const pencil = await card.findByRole("button", { name: WAITING });
    pencil.focus();
    await userEvent.keyboard("{Enter}");
    expect(document.activeElement).toBe(
      card.getByRole("button", { name: "Edit Soul" }),
    );
  });

  it("is named only in the chat of the expert it waits for", async () => {
    renderPage();
    await type("Maria", "Crisp.");
    const maria = await findCard("Maria");
    await userEvent.click(maria.getByRole("button", { name: "Chat" }));
    const chat = await screen.findByRole("complementary", {
      name: "Chat with Maria",
    });
    expect(within(chat).getByText(LINE)).toBeDefined();
    await userEvent.click(
      within(chat).getByRole("button", { name: "Back to the Soul" }),
    );
    await waitFor(() => expect(identity().value).toBe("Crisp."));

    const zara = await findCard("Zara");
    await userEvent.click(zara.getByRole("button", { name: "Chat" }));
    const other = await screen.findByRole("complementary", {
      name: "Chat with Zara",
    });
    expect(within(other).queryByText(LINE)).toBeNull();
  });

  it.each([
    ["one's own expert", "Maria"],
    ["a team's", "Robin"],
  ])(
    "reads only %s again when the Soul opens, and says who changed it",
    async (_, name) => {
      renderPage();
      await type(name, "Crisp.");
      await userEvent.click(
        screen.getByRole("button", { name: "Close Soul panel" }),
      );
      saved[name] = "Somebody else's.";
      asked = [];
      const card = await findCard(name);
      await userEvent.click(card.getByRole("button", { name: WAITING }));
      expect(
        await screen.findByText(
          new RegExp(`^${name}'s Soul has changed since you wrote this`),
        ),
      ).toBeDefined();
      expect(identity().value).toBe("Crisp.");
      expect(asked).toEqual([name]);
    },
  );

  it("waits no more once the panel finds that somebody else saved the same", async () => {
    renderPage();
    await type("Maria", "Crisp.");
    await userEvent.click(
      screen.getByRole("button", { name: "Close Soul panel" }),
    );
    // The list goes on showing the Soul from before.
    saved.Maria = "Crisp.";
    const card = await findCard("Maria");
    await userEvent.click(card.getByRole("button", { name: WAITING }));
    await waitFor(() => expect(screen.queryByText(HERE)).toBeNull());
    await userEvent.click(
      screen.getByRole("button", { name: "Close Soul panel" }),
    );
    expect(
      await card.findByRole("button", { name: "Edit Soul" }),
    ).toBeDefined();
  });

  it("goes on in an open panel while the session is dropped", async () => {
    const lee = { id: "user-lee" } as User;
    act(() => useAuthStore.setState({ user: lee }));
    onTestFinished(() => act(() => useAuthStore.setState({ user: null })));
    renderPage();
    await type("Maria", "Crisp.");

    act(() => useAuthStore.setState({ user: null }));
    expect(identity().value).toBe("Crisp.");
    await userEvent.type(identity(), " Short.");
    act(() => useAuthStore.setState({ user: lee }));
    expect(identity().value).toBe("Crisp. Short.");
  });

  it.each(["Maria", "Robin"])(
    "of %s doesn't come back over a newer Soul once the server has had it",
    async (name) => {
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });
      isListNew = true;
      renderPage(queryClient);
      await type(name, "Crisp.");
      await userEvent.click(
        screen.getByRole("button", { name: "Close Soul panel" }),
      );
      // Else it is the panel that reads it, while it slides away.
      await waitFor(() =>
        expect(screen.queryByRole("textbox", { name: "Voice" })).toBeNull(),
      );
      const card = await findCard(name);
      await card.findByRole("button", { name: WAITING });

      saved[name] = "Crisp.";
      await act(() => queryClient.refetchQueries());
      await card.findByRole("button", { name: "Edit Soul" });
      saved[name] = "Newer.";
      await act(() => queryClient.refetchQueries());
      await userEvent.click(card.getByRole("button", { name: "Edit Soul" }));
      await waitFor(() => expect(identity().value).toBe("Newer."));
    },
  );

  it("is still there after another page, and not in another organization", async () => {
    const page = renderPage();
    await type("Maria", "Crisp.");
    page.unmount();

    renderPage();
    const waiting = async () =>
      (await findCard("Maria")).queryByRole("button", { name: WAITING });
    expect(await waiting()).not.toBeNull();

    act(() => useOrgTeamStore.setState({ activeOrgID: null }));
    expect(await waiting()).toBeNull();
    act(() => useOrgTeamStore.setState({ activeOrgID: "org-acme" }));
    expect(await waiting()).not.toBeNull();
  });
});
