import { QueryClient, focusManager } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getGetV2ListWorkspacesMockHandler,
  getPatchV2UpdateWorkspaceMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";

import { DESIGN, GENERAL, OPS } from "../../__tests__/fixtures";
import { renderPage } from "../../__tests__/render-page";
import TeamPlacePage from "../page";
import { GRACE, NADIA, NICHOLAS, serveTeam, signInAs, signOut } from "./place";

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useParams: () => ({ teamId: "team-design" }),
    useRouter: () => ({
      push: vi.fn(),
      replace: vi.fn(),
      prefetch: vi.fn(),
    }),
    usePathname: () => "/teams/team-design",
    useSearchParams: () => new URLSearchParams(),
  };
});

const TEAM = { ...DESIGN, description: "Brand and launch work" };

let sent: unknown[];
let team: TeamResponse;

/** Design's page, whose settings are saved as the server would. */
function openPage(
  fields: Partial<TeamResponse> = {},
  queryClient?: QueryClient,
) {
  team = { ...TEAM, ...fields };
  serveTeam({ team });
  server.use(
    http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () =>
      HttpResponse.json(team),
    ),
    getGetV2ListWorkspacesMockHandler(() => [GENERAL, team, OPS]),
    getPatchV2UpdateWorkspaceMockHandler(async ({ request }) => {
      const changes = (await request.json()) as Partial<TeamResponse>;
      sent.push(changes);
      team = { ...team, ...changes };
      return team;
    }),
  );
  renderPage(
    <>
      <TeamPlacePage />
      <Toaster />
    </>,
    { queryClient },
  );
}

async function openSettings() {
  await userEvent.click(
    await screen.findByRole("button", { name: "Team settings" }),
  );
  return within(await screen.findByRole("dialog"));
}

async function replaceText(field: HTMLElement, text: string) {
  await userEvent.clear(field);
  if (text) await userEvent.type(field, text);
}

function isOff(button: HTMLElement) {
  return (button as HTMLButtonElement).disabled;
}

beforeEach(() => {
  sent = [];
  signInAs(NICHOLAS);
});

afterEach(() => {
  signOut();
  focusManager.setFocused(undefined);
});

describe("A team's settings", () => {
  it("sends only what changed, and the page and the sidebar follow", async () => {
    openPage();
    const dialog = await openSettings();
    expect(
      dialog.getByRole("heading", { name: "Design settings" }),
    ).toBeDefined();
    const save = dialog.getByRole("button", { name: "Save" });
    expect(isOff(save)).toBe(true);

    await replaceText(dialog.getByLabelText("Name"), "Brand");
    await userEvent.click(save);

    expect(await screen.findByText("Team updated")).toBeDefined();
    expect(sent).toEqual([{ name: "Brand" }]);
    expect(
      await screen.findByRole("heading", { level: 1, name: "Brand" }),
    ).toBeDefined();
    expect(useOrgTeamStore.getState().teams.map((each) => each.name)).toContain(
      "Brand",
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("empties what the team is for, and then asks for it", async () => {
    openPage();
    const dialog = await openSettings();

    await replaceText(dialog.getByLabelText("What is it for?"), "");
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(sent).toEqual([{ description: "" }]));
    await userEvent.click(
      await screen.findByRole("button", { name: "Say what it's for" }),
    );
    expect(await screen.findByLabelText("What is it for?")).toBeDefined();
  });

  it("asks nobody else what the team is for", async () => {
    signInAs(GRACE);
    openPage({ description: null });

    expect(
      await screen.findByText("Team admin: Nadia. Ask Nadia to add someone."),
    ).toBeDefined();
    expect(screen.queryByText("Say what it's for")).toBeNull();
    expect(screen.queryByRole("button", { name: "Team settings" })).toBeNull();
  });

  it("isn't changed by what somebody else saves meanwhile", async () => {
    openPage();
    const dialog = await openSettings();
    team = { ...team, description: "Theirs", join_policy: "PRIVATE" };
    // Coming back to the tab reads the team again.
    focusManager.setFocused(false);
    focusManager.setFocused(true);
    await screen.findByText("Theirs");

    await replaceText(dialog.getByLabelText("Name"), "Brand");
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(sent).toEqual([{ name: "Brand" }]));
  });

  it("keeps the draft when reading the team again fails", async () => {
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retryDelay: 0 } },
    });
    openPage({}, queryClient);
    const dialog = await openSettings();
    await replaceText(dialog.getByLabelText("Name"), "Brand");
    let failures = 0;
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () => {
        failures += 1;
        return HttpResponse.json({ detail: "no" }, { status: 500 });
      }),
    );

    focusManager.setFocused(false);
    focusManager.setFocused(true);
    await waitFor(() => {
      expect(failures).toBeGreaterThan(1);
      expect(queryClient.isFetching()).toBe(0);
    });

    expect(screen.queryByText("We couldn't load this team.")).toBeNull();
    expect(dialog.getByLabelText<HTMLInputElement>("Name").value).toBe("Brand");
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(sent).toEqual([{ name: "Brand" }]));
  });

  it("doesn't take the spaces around a saved name for a change", async () => {
    openPage({ name: " Design " });
    const dialog = await openSettings();
    expect(isOff(dialog.getByRole("button", { name: "Save" }))).toBe(true);

    await replaceText(dialog.getByLabelText("What is it for?"), "Offers");
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(sent).toEqual([{ description: "Offers" }]));
  });

  it("keeps what is typed in both fields", async () => {
    openPage();
    const dialog = await openSettings();

    await expectTypingKept(
      dialog.getByLabelText<HTMLInputElement>("Name"),
      "ab",
      2,
    );
    await expectTypingKept(
      dialog.getByLabelText<HTMLInputElement>("What is it for?"),
      " and ",
      5,
    );
  });

  it.each([
    ["Ops", "Another team is called Ops."],
    ["general", "General is the team everyone is in. Pick another name."],
  ])("doesn't save the name %s", async (name, reason) => {
    openPage();
    const dialog = await openSettings();

    await replaceText(dialog.getByLabelText("Name"), name);

    expect(await dialog.findByText(reason)).toBeDefined();
    expect(isOff(dialog.getByRole("button", { name: "Save" }))).toBe(true);
  });

  it("says beside the name why the server refused it", async () => {
    openPage();
    server.use(
      http.patch("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () =>
        HttpResponse.json(
          {
            detail:
              "Another team in this organization is already called Hidden.",
          },
          { status: 400 },
        ),
      ),
    );
    const dialog = await openSettings();
    const name = dialog.getByLabelText("Name");

    await replaceText(name, "Hidden");
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    const refusal = await dialog.findByText(/is already called Hidden/);
    expect(refusal).toBeDefined();
    await userEvent.type(name, "s");
    expect(dialog.queryByText(/is already called Hidden/)).toBeNull();
  });

  it("stays open when saving fails", async () => {
    openPage();
    server.use(
      http.patch("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () =>
        HttpResponse.json({ detail: "Something broke" }, { status: 500 }),
      ),
    );
    const dialog = await openSettings();

    await replaceText(dialog.getByLabelText("Name"), "Brand");
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    expect(await screen.findByText("Failed to update team")).toBeDefined();
    const stillOpen = within(screen.getByRole("dialog"));
    expect(stillOpen.getByLabelText<HTMLInputElement>("Name").value).toBe(
      "Brand",
    );
  });

  it("puts a refusal under the name only when the name was refused", async () => {
    openPage();
    server.use(
      http.patch("/api/proxy/api/orgs/:orgId/workspaces/:wsId", () =>
        HttpResponse.json(
          { detail: "That can't be changed." },
          { status: 400 },
        ),
      ),
    );
    const dialog = await openSettings();

    await replaceText(dialog.getByLabelText("Name"), "Brand");
    await replaceText(dialog.getByLabelText("What is it for?"), "Offers");
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    expect(await screen.findByText("Failed to update team")).toBeDefined();
    const stillOpen = within(screen.getByRole("dialog"));
    expect(stillOpen.queryByText("That can't be changed.")).toBeNull();
    expect(isOff(stillOpen.getByRole("button", { name: "Save" }))).toBe(false);
  });

  it("asks before an open team goes private, counting who stops seeing it", async () => {
    openPage();
    const dialog = await openSettings();
    const isPrivate = dialog.getByRole("radio", {
      name: "Only people who are added",
    });

    await userEvent.click(isPrivate);
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    expect(
      await dialog.findByRole("heading", { name: "Make Design private?" }),
    ).toBeDefined();
    const [stay, stop] = dialog.getAllByRole("listitem");
    expect(within(stay).getByText("Stay in it")).toBeDefined();
    expect(await within(stay).findByText("4")).toBeDefined();
    // Priya. Elena isn't in the team either, but sees every team.
    expect(within(stop).getByText("Stop seeing Design")).toBeDefined();
    expect(await within(stop).findByText("1")).toBeDefined();
    expect(dialog.queryByText(/still see/)).toBeNull();
    expect(sent).toEqual([]);

    await userEvent.click(dialog.getByRole("button", { name: "Keep it open" }));
    expect(
      dialog.getByRole<HTMLInputElement>("radio", { name: "Anyone at Acme" })
        .checked,
    ).toBe(true);

    await userEvent.click(
      dialog.getByRole("radio", { name: "Only people who are added" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));
    await userEvent.click(
      await dialog.findByRole("button", { name: "Make Design private" }),
    );

    await waitFor(() => expect(sent).toEqual([{ join_policy: "PRIVATE" }]));
    expect(await screen.findByText("Private")).toBeDefined();
  });

  it("asks before a private team opens to everyone, counting who starts seeing it", async () => {
    openPage({ join_policy: "PRIVATE" });
    const dialog = await openSettings();

    await userEvent.click(
      dialog.getByRole("radio", { name: "Anyone at Acme" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    expect(
      await dialog.findByRole("heading", {
        name: "Open Design to everyone at Acme?",
      }),
    ).toBeDefined();
    const group = within(dialog.getByRole("listitem"));
    expect(group.getByText("Can see it and join")).toBeDefined();
    // Priya. Elena isn't in the team either, but sees every team already.
    expect(await group.findByText("1")).toBeDefined();
    expect(
      group.getByText(
        "Design joins their list of teams, with its name, what it's for and who is in it. Whoever joins can use its workflows, experts and connections.",
      ),
    ).toBeDefined();
    expect(
      dialog.getByText(
        "Nobody is added now. People who join stay in if you make it private again.",
      ),
    ).toBeDefined();
    expect(sent).toEqual([]);

    await userEvent.click(
      dialog.getByRole("button", { name: "Keep it private" }),
    );
    expect(
      dialog.getByRole<HTMLInputElement>("radio", {
        name: "Only people who are added",
      }).checked,
    ).toBe(true);
    expect(sent).toEqual([]);

    await userEvent.click(
      dialog.getByRole("radio", { name: "Anyone at Acme" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));
    await userEvent.click(
      await dialog.findByRole("button", { name: "Open Design" }),
    );

    await waitFor(() => expect(sent).toEqual([{ join_policy: "OPEN" }]));
    expect(await screen.findByText("Team updated")).toBeDefined();
  });

  it("asks without a number when it can't read who is in the team", async () => {
    openPage({ join_policy: "PRIVATE" });
    server.use(
      http.get("/api/proxy/api/orgs/:orgId/workspaces/:wsId/members", () =>
        HttpResponse.json({ detail: "no" }, { status: 403 }),
      ),
    );
    const dialog = await openSettings();
    await userEvent.click(
      dialog.getByRole("radio", { name: "Anyone at Acme" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    const group = within(await dialog.findByRole("listitem"));
    expect(group.getByText("Can see it and join")).toBeDefined();
    expect(group.queryByText(/^\d+$/)).toBeNull();
    expect(dialog.getByRole("button", { name: "Open Design" })).toBeDefined();
  });

  it("lets a team admin say who manages the team's experts", async () => {
    signInAs(NADIA);
    openPage({ is_team_admin: true });
    const dialog = await openSettings();

    await userEvent.click(
      dialog.getByRole("combobox", { name: "Who can manage Design's experts" }),
    );
    await userEvent.click(
      await screen.findByRole("option", { name: "Every member" }),
    );
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    await waitFor(() => expect(sent).toEqual([{ expert_managers: "MEMBERS" }]));
    expect(screen.queryByText(/always can/)).toBeNull();
  });

  it("asks before it drops what was changed", async () => {
    openPage();
    let dialog = await openSettings();
    await replaceText(dialog.getByLabelText("Name"), "Brand");

    await userEvent.click(dialog.getByRole("button", { name: "Close" }));
    expect(
      await dialog.findByRole("heading", {
        name: "Discard your changes to Design?",
      }),
    ).toBeDefined();
    await userEvent.click(dialog.getByRole("button", { name: "Keep editing" }));
    expect(dialog.getByLabelText<HTMLInputElement>("Name").value).toBe("Brand");

    await userEvent.click(dialog.getByRole("button", { name: "Close" }));
    await userEvent.click(
      await dialog.findByRole("button", { name: "Discard" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(sent).toEqual([]);

    dialog = await openSettings();
    expect(dialog.getByLabelText<HTMLInputElement>("Name").value).toBe(
      "Design",
    );
    await userEvent.click(dialog.getByRole("button", { name: "Close" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("changes only what General is for", async () => {
    openPage({ ...GENERAL, id: DESIGN.id });
    const dialog = await openSettings();

    expect(dialog.getByText("General keeps its name.")).toBeDefined();
    expect(dialog.getByLabelText<HTMLInputElement>("Name").disabled).toBe(true);
    expect(
      dialog.getByText(
        "Everyone at Acme is in General. It can't be made private.",
      ),
    ).toBeDefined();
    expect(dialog.queryByRole("radio")).toBeNull();
    expect(dialog.queryByText(/experts/)).toBeNull();
    expect(
      dialog.getByLabelText("What is it for?").getAttribute("placeholder"),
    ).toBe("The team everyone at Acme is in");

    await userEvent.type(
      dialog.getByLabelText("What is it for?"),
      "News for all",
    );
    await userEvent.click(dialog.getByRole("button", { name: "Save" }));

    await waitFor(() =>
      expect(sent).toEqual([{ description: "News for all" }]),
    );
  });

  it("leaves a long name out of its sentences", async () => {
    openPage({ name: "International Partnerships and Alliances" });
    const dialog = await openSettings();

    expect(
      dialog.getByRole("heading", { name: "Team settings" }),
    ).toBeDefined();
    expect(
      dialog.getByText("Who can manage this team's experts"),
    ).toBeDefined();
  });
});
