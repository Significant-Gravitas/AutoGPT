import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { server } from "@/mocks/mock-server";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL, OPS } from "../../__tests__/fixtures";
import {
  GOOGLE,
  MARIA,
  QUINN,
  SLACK,
  STRIPE,
  connection as sharedConnection,
  renderExpertsTab,
  servePlanStopped,
  serveTeamExperts,
} from "./experts";
import {
  ELENA,
  GRACE,
  NADIA,
  NICHOLAS,
  serveTeam,
  signInAs,
  signOut,
} from "./place";

const toastSpy = vi.hoisted(() => vi.fn(() => ({ dismiss: vi.fn() })));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast: toastSpy,
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ teamId: "team-design" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/teams/team-design",
  useSearchParams: () => new URLSearchParams(),
}));

const RUN_BY_ME: TeamResponse = { ...DESIGN, is_team_admin: true };
const HUBSPOT = {
  name: "hubspot",
  service: "hubspot",
  description: "CRM, contacts and deals",
  supported_auth_types: ["api_key" as const],
};
const MINE = {
  id: "mine-1",
  provider: "hubspot",
  service: "hubspot",
  type: "api_key",
  title: "Sales pipeline",
};

const GIVEN = sharedConnection(MINE.id, MINE.provider, { title: MINE.title });

function openTab(
  served: Parameters<typeof serveTeamExperts>[0] = {},
  team = RUN_BY_ME,
) {
  serveTeam({ team });
  serveTeamExperts(served);
  server.use(
    getGetV1ListProvidersMockHandler([HUBSPOT]),
    getGetV2ListWorkspacesMockHandler([GENERAL, team, OPS]),
  );
  renderExpertsTab();
}

/** Takes what is connected and given, in order. */
function serveConnecting(canGive: () => boolean = () => true) {
  const sent: unknown[] = [];
  server.use(
    http.get("*/api/integrations/credentials", () =>
      HttpResponse.json(sent.includes("connected") ? [MINE] : []),
    ),
    http.post("*/api/integrations/:provider/credentials", async () => {
      sent.push("connected");
      return HttpResponse.json({ ...MINE, made_new: true }, { status: 201 });
    }),
    http.post(
      "*/api/integrations/credentials/:id/give",
      async ({ request, params }) => {
        sent.push([params.id, await request.json()]);
        return canGive()
          ? HttpResponse.json({ given: true, credential: GIVEN })
          : HttpResponse.json({ detail: "No" }, { status: 409 });
      },
    ),
  );
  return sent;
}

async function openForm(button: string) {
  await userEvent.click(await screen.findByRole("button", { name: button }));
  const dialog = within(await screen.findByRole("dialog"));
  await userEvent.click(
    await dialog.findByRole("button", { name: /^HubSpot/ }),
  );
  await userEvent.type(await dialog.findByLabelText("Name"), "Sales pipeline");
  await userEvent.type(dialog.getByLabelText("API key"), "a-key-to-test-with");
  return dialog;
}

describe("Connecting for a team", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(() => {
    vi.useRealTimers();
    signOut();
  });

  it("connects it, gives it to the team, and says so once", async () => {
    openTab({ connections: [STRIPE] });
    const sent = serveConnecting();
    const dialog = await openForm("Connect for Design");
    expect(dialog.getByText("For Design")).toBeDefined();
    expect(
      dialog.getByText(
        "Everyone in Design can use this key, and the experts you choose. It is Design's from then on, and you can't take it back.",
      ),
    ).toBeDefined();
    expect(
      dialog.getByText("Nobody can read the key once it is saved."),
    ).toBeDefined();
    await userEvent.click(
      dialog.getByRole("button", { name: "Connect for Design" }),
    );

    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Design has HubSpot",
          description:
            "All 9 members of Design can use it. Choose which experts do.",
        }),
      ),
    );
    expect(toastSpy).toHaveBeenCalledTimes(1);
    expect(sent).toEqual([
      "connected",
      ["mine-1", { team_id: DESIGN.id, confirm_sign_in: true }],
    ]);
  });

  it("says who can use it in a team of one", async () => {
    openTab({ connections: [STRIPE] }, { ...RUN_BY_ME, member_count: 1 });
    serveConnecting();
    const dialog = await openForm("Connect for Design");
    await userEvent.click(
      dialog.getByRole("button", { name: "Connect for Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          description:
            "You're the only one in Design so far. Everyone who joins can use it. Choose which experts do.",
        }),
      ),
    );
  });

  it("can be kept for oneself after all", async () => {
    openTab({ connections: [STRIPE] });
    const sent = serveConnecting();
    const dialog = await openForm("Connect for Design");
    await userEvent.click(dialog.getByRole("button", { name: "Change" }));
    const teams = within(
      dialog.getByRole("radiogroup", { name: "Which team?" }),
    );
    expect(
      teams.getAllByRole("radio").map((choice) => choice.textContent),
    ).toEqual([
      expect.stringMatching(/Just you/),
      expect.stringMatching(
        /Design9 members\. Everyone in it can use it, and the experts you choose\./,
      ),
    ]);
    await userEvent.click(teams.getByRole("radio", { name: /^Just you/ }));
    await userEvent.click(dialog.getByRole("button", { name: "Save API key" }));
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "API key saved" }),
      ),
    );
    expect(sent).toEqual(["connected"]);
  });

  it("says when it is still only theirs, and tries again", async () => {
    let canGive = false;
    openTab({ connections: [STRIPE] });
    const sent = serveConnecting(() => canGive);
    const dialog = await openForm("Connect for Design");
    await userEvent.click(
      dialog.getByRole("button", { name: "Connect for Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Connected, but it is still only yours",
          description:
            "Sales pipeline couldn't be given to Design. It is on your own list.",
        }),
      ),
    );
    canGive = true;
    const calls = toastSpy.mock.calls as unknown as [
      { action: React.ReactElement<{ onClick: () => void }> },
    ][];
    calls[0][0].action.props.onClick();
    await waitFor(() =>
      expect(toastSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({ title: "Design has HubSpot" }),
      ),
    );
    expect(sent.filter((each) => each === "connected")).toHaveLength(1);
  });

  it("is there for the organization's admins in the team, and offers the organization", async () => {
    signInAs(ELENA);
    openTab({ connections: [STRIPE] }, DESIGN);
    const dialog = await openForm("Connect for Design");
    await userEvent.click(dialog.getByRole("button", { name: "Change" }));
    const acme = dialog.getByRole("radio", { name: /^Acme/ });
    expect(acme.textContent).toContain(
      "All 12 members of Acme, and any team's expert that is given it.",
    );
    await userEvent.click(acme);
    expect(
      dialog.getByText(
        "Everyone at Acme can use this key, and any team's expert that is given it. It is Acme's from then on, and you can't take it back.",
      ),
    ).toBeDefined();
    expect(
      dialog.getByRole("button", { name: "Connect for Acme" }),
    ).toBeDefined();
  });

  it("connects for the organization from General", async () => {
    signInAs(NICHOLAS);
    openTab(
      { experts: [], connections: [SLACK] },
      { ...GENERAL, id: DESIGN.id },
    );
    const sent = serveConnecting();
    const dialog = await openForm("Connect for Acme");
    await userEvent.click(
      dialog.getByRole("button", { name: "Connect for Acme" }),
    );
    await waitFor(() =>
      expect(sent).toContainEqual([
        "mine-1",
        { team_id: null, confirm_sign_in: true },
      ]),
    );
  });

  it("isn't offered to a member", async () => {
    signInAs(GRACE);
    openTab({ connections: [STRIPE] }, DESIGN);
    await screen.findByRole("listitem", { name: "Stripe" });
    // Known once the members are, who say what the person may do.
    await screen.findByText(
      /^Design's team admins, and .* connect and remove these\.$/,
    );
    expect(screen.queryByRole("button", { name: /^Connect for/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /^More for/ })).toBeNull();
  });

  it.each([
    [
      "ended" as const,
      "Acme's plan ended on Dec 20, so nothing new can be connected until it's renewed. Removing still works.",
    ],
    [
      "none" as const,
      "Acme has no plan yet, so nothing new can be connected until it has one. Removing still works.",
    ],
  ])("waits for a plan while it is %s", async (state, sentence) => {
    // The date gets its year once that is over.
    vi.useFakeTimers({
      toFake: ["Date"],
      now: new Date("2026-12-23T15:00:00Z"),
    });
    servePlanStopped(state);
    openTab({ connections: [STRIPE] });
    const button = await screen.findByRole("button", {
      name: "Connect for Design",
    });
    await waitFor(() => expect(button).toHaveProperty("disabled", true));
    expect(screen.getByText(sentence)).toBeDefined();
    expect(
      screen.getByRole("button", { name: "More for Stripe, Acme payments" }),
    ).toBeDefined();
  });
});

describe("Removing a connection", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  async function askToRemove(
    connection: SharedCredentialMeta,
    service: string,
    answer: () => Response,
    team = RUN_BY_ME,
  ) {
    let connections = [STRIPE, GOOGLE, SLACK];
    if (!connections.includes(connection))
      connections = [...connections, connection];
    const removed: string[] = [];
    openTab(
      { connections, uses: { [MARIA.id]: [connection.id], [QUINN.id]: [] } },
      team,
    );
    server.use(
      http.get("*/api/integrations/shared-credentials", () =>
        HttpResponse.json(connections),
      ),
      http.delete("*/api/integrations/shared-credentials/:id", ({ params }) => {
        removed.push(String(params.id));
        const response = answer();
        if (response.ok)
          connections = connections.filter(({ id }) => id !== params.id);
        return response;
      }),
    );
    await screen.findByText(/Maria uses it/);
    await userEvent.click(
      screen.getByRole("button", {
        name: new RegExp(`^More for ${service}, `),
      }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", {
        name: "Remove for everyone in Design…",
      }),
    );
    const dialog = within(
      await screen.findByRole("dialog", {
        name: `Remove ${service} from Design?`,
      }),
    );
    return { dialog, removed };
  }

  const gone = (revoked: boolean | null) => () =>
    HttpResponse.json({ deleted: true, revoked });

  it("says what stops and what stays, then removes it", async () => {
    const { dialog, removed } = await askToRemove(GOOGLE, "Google", gone(true));
    expect(
      dialog.getAllByRole("listitem").map((line) => line.textContent),
    ).toEqual([
      "All 9 members of Design stop using itIn Design's workflows and in their own runsStops",
      "Maria stops using itUntil Maria is given another Google connectionStops",
      "design@acme.test is signed out at Google",
      "Stripe, and Acme's SlackKept",
    ]);
    expect(
      dialog.getByText("It stops for everyone in Design, not only for you."),
    ).toBeDefined();
    expect(removed).toEqual([]);
    await userEvent.click(
      dialog.getByRole("button", { name: "Remove for everyone in Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Removed Google from Design",
          description: "It is signed out at Google.",
        }),
      ),
    );
    expect(removed).toEqual([GOOGLE.id]);
    await waitFor(() =>
      expect(screen.queryByRole("listitem", { name: "Google" })).toBeNull(),
    );
  });

  it("speaks to somebody who is alone in the team", async () => {
    const { dialog } = await askToRemove(
      STRIPE,
      "Stripe",
      () => HttpResponse.json({ deleted: true, revoked: null }),
      { ...RUN_BY_ME, member_count: 1 },
    );
    expect(dialog.getByText("It stops for everyone in Design.")).toBeDefined();
    expect(dialog.getAllByRole("listitem")[0].textContent).toBe(
      "You stop using itIn Design's workflows and in your own runsStops",
    );
  });

  it("says that a key goes on working at the service", async () => {
    const { dialog } = await askToRemove(STRIPE, "Stripe", gone(null));
    expect(
      dialog.getByText(
        "It keeps working at Stripe until someone turns it off there.",
      ),
    ).toBeDefined();
  });

  it.each([
    [
      "says that a pasted token goes on working",
      { mcp_auth_scheme: "bearer" as const },
      "The key is deleted here",
    ],
    [
      "says of a sign-in to an MCP server that it may",
      {},
      "It may keep working at Tools until someone turns it off there.",
    ],
  ])("%s", async (_, fields, line) => {
    const tools = sharedConnection("mcp-1", "mcp", {
      type: "oauth2",
      title: "MCP: tools.test",
      service_name: "Tools",
      ...fields,
    });
    const { dialog } = await askToRemove(tools, "Tools", gone(null));
    expect(dialog.getByText(line)).toBeDefined();
    expect(dialog.queryByText(/is signed out at/)).toBeNull();
    await userEvent.click(
      dialog.getByRole("button", { name: "Remove for everyone in Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Removed Tools from Design",
          description: "It may still work at Tools. Take it away there too.",
          duration: Infinity,
        }),
      ),
    );
  });

  it("says what becomes of a saved login", async () => {
    const mail = sharedConnection("mail-1", "smtp", {
      type: "user_password",
      title: "Newsletter",
    });
    const { dialog } = await askToRemove(mail, "Smtp", gone(null));
    expect(
      dialog.getByText("The username and password are deleted here"),
    ).toBeDefined();
    expect(
      dialog.getByText(
        "The password stays the same at Smtp until someone changes it there.",
      ),
    ).toBeDefined();
  });

  it("warns when the service couldn't be told", async () => {
    const { dialog } = await askToRemove(GOOGLE, "Google", gone(false));
    await userEvent.click(
      dialog.getByRole("button", { name: "Remove for everyone in Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          description:
            "We couldn't sign it out at Google. Take away AutoGPT's access there too.",
          duration: Infinity,
        }),
      ),
    );
    await waitFor(() =>
      expect(screen.queryByRole("listitem", { name: "Google" })).toBeNull(),
    );
  });

  it("says why it can't be while a trigger uses it", async () => {
    const { dialog } = await askToRemove(GOOGLE, "Google", () =>
      HttpResponse.json({ detail: "Triggers use it" }, { status: 409 }),
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Remove for everyone in Design" }),
    );
    const refusal = within(
      await screen.findByRole("dialog", {
        name: "Google can't be removed yet",
      }),
    );
    expect(
      refusal.getByText(
        "A trigger uses this connection. Remove the trigger first.",
      ),
    ).toBeDefined();
    expect(toastSpy).not.toHaveBeenCalled();
  });

  it("stays when it can't be removed for another reason", async () => {
    const { dialog } = await askToRemove(GOOGLE, "Google", () =>
      HttpResponse.json({ detail: "Down" }, { status: 500 }),
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Remove for everyone in Design" }),
    );
    expect((await dialog.findByRole("alert")).textContent).toBe(
      "Couldn't remove Google. Please try again.",
    );
    expect(dialog.getByRole("button", { name: "Keep it" })).toBeDefined();
  });
});
