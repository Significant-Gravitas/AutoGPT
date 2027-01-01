import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV2ListChatConnectionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetV1ListCredentialsMockHandler,
  getGetV1ListProvidersMockHandler,
} from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { ProviderMetadata } from "@/app/api/__generated__/models/providerMetadata";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { servePlanStopped } from "@/app/(platform)/teams/[teamId]/__tests__/experts";
import {
  GRACE,
  LEE,
  NADIA,
  NICHOLAS,
  serveTeam,
  signInAs,
  signOut,
  teamMember,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import {
  DESIGN,
  GENERAL,
  OPS,
} from "@/app/(platform)/teams/__tests__/fixtures";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import SettingsIntegrationsPage from "../page";

const toastSpy = vi.hoisted(() => vi.fn(() => ({ dismiss: vi.fn() })));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast: toastSpy,
}));

function own(
  id: string,
  provider: string,
  fields: Partial<CredentialsMetaResponse> = {},
): CredentialsMetaResponse {
  return {
    id,
    provider,
    service: provider,
    type: "api_key",
    title: null,
    scopes: null,
    username: null,
    host: null,
    is_managed: false,
    ...fields,
  };
}

const ALL = ["gmail.modify", "gmail.send", "calendar", "drive.file"].map(
  (name) => `https://www.googleapis.com/auth/${name}`,
);
const GOOGLE = own("google-1", "google", {
  type: "oauth2",
  title: NADIA.email,
  username: NADIA.email,
  scopes: ALL,
});
const BILLING = own("google-2", "google", {
  type: "oauth2",
  title: "billing@acme.test",
  username: "billing@acme.test",
  scopes: ALL,
});
const GITHUB = own("github-1", "github", { title: "acme-release-bot" });
const CHATGPT = own("codex-1", "codex", {
  type: "oauth2",
  title: "My ChatGPT",
  service: "openai",
});

const MINE: TeamResponse = { ...DESIGN, is_team_admin: true, member_count: 3 };
const LEES: TeamResponse = { ...OPS, is_member: true };

/** Takes what is given; answers with `status` until told otherwise. */
function openPage(
  answer: () => Response | null = () => null,
  {
    google = GOOGLE,
    teams = [GENERAL, MINE, LEES],
    people = [GRACE, LEE],
    more = [] as CredentialsMetaResponse[],
    providers = [] as ProviderMetadata[],
  } = {},
) {
  serveTeam({ team: MINE });
  const sent: unknown[] = [];
  server.use(
    getGetV1ListCredentialsMockHandler([
      google,
      BILLING,
      GITHUB,
      CHATGPT,
      ...more,
    ]),
    getGetV1ListProvidersMockHandler(providers),
    getGetV2ListChatConnectionsMockHandler200(),
    http.get("*/api/integrations/:provider/credentials", () =>
      HttpResponse.json([]),
    ),
    getGetV2ListWorkspacesMockHandler(teams),
    http.get("*/api/orgs/:orgId/workspaces/:teamId/members", ({ params }) =>
      HttpResponse.json(
        params.teamId === MINE.id
          ? [
              teamMember(NADIA, { is_admin: true }),
              ...people.map((person) => teamMember(person)),
            ]
          : [teamMember(LEE, { is_admin: true }), teamMember(NADIA)],
      ),
    ),
    http.post(
      "*/api/integrations/credentials/:id/give",
      async ({ params, request }) => {
        sent.push([params.id, await request.json()]);
        return (
          answer() ??
          HttpResponse.json({
            given: true,
            credential: {
              ...[GOOGLE, BILLING, GITHUB].find(({ id }) => id === params.id),
              owner_type: "TEAM",
              team_id: MINE.id,
            },
          })
        );
      },
    ),
  );
  render(<SettingsIntegrationsPage />);
  return sent;
}

async function openGive(title: string) {
  await userEvent.click(
    await screen.findByRole("button", { name: `More for ${title}` }),
  );
  await userEvent.click(
    await screen.findByRole("menuitem", { name: "Give to a team…" }),
  );
  return within(
    await screen.findByRole("dialog", { name: `Give ${title} to a team?` }),
  );
}

const lines = (dialog: Pick<typeof screen, "getAllByRole">) =>
  dialog.getAllByRole("listitem").map((line) => line.textContent);

describe("Giving one's own connection to a team", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  it("asks which team, says what it means, and gives it for good", async () => {
    const sent = openPage();
    const dialog = await openGive(NADIA.email);
    expect(
      dialog.getByRole("button", { name: "Give it to a team" }),
    ).toHaveProperty("disabled", true);

    const lees = await dialog.findByRole("radio", { name: /^Ops/ });
    expect(lees.getAttribute("aria-disabled")).toBe("true");
    await waitFor(() =>
      expect(lees.textContent).toContain("Lee Chen connects for Ops."),
    );
    await userEvent.click(dialog.getByRole("radio", { name: /^Design/ }));

    expect(
      await dialog.findByText("Grace and Lee will act as you at Google"),
    ).toBeDefined();
    expect(lines(dialog)).toEqual([
      "Grace and Lee will act as you at GoogleIn Design's workflows and in their own runs. So will anyone who joins Design, and the experts you choose.",
      "They can read and send your mail, and change your calendarThey can move your mail to the trash. In your Drive they can open, edit and delete the files picked or made here.",
      "It moves to Design and leaves your listWorkflows that already use it keep working. Yours too, while you're in Design.",
      "You can't take it backDesign can only remove it, which signs it out at Google for everyone.",
    ]);
    expect(dialog.getByText(/like design@acme\.test/)).toBeDefined();
    expect(sent).toEqual([]);

    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: `${NADIA.email} is Design's`,
          description: "Choose which of Design's experts use it.",
        }),
      ),
    );
    expect(sent).toEqual([
      [GOOGLE.id, { team_id: MINE.id, confirm_sign_in: true }],
    ]);
  });

  it("names the account where it isn't the person's own address", async () => {
    openPage();
    const dialog = await openGive("billing@acme.test");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    expect(
      await dialog.findByText(
        "Grace and Lee will act as billing@acme.test at Google",
      ),
    ).toBeDefined();
    expect(
      dialog.getByText(
        "They can read and send its mail, and change its calendar",
      ),
    ).toBeDefined();
  });

  it("says less about a key", async () => {
    openPage();
    const dialog = await openGive("acme-release-bot");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    expect(lines(dialog)).toEqual([
      "All 3 members of Design can use it, and the experts you chooseNobody can read the key.",
      "It moves to Design and leaves your listWorkflows that already use it keep working. Yours too, while you're in Design.",
      "You can't take it backDesign can only remove it.",
    ]);
    expect(dialog.queryByText(/Rather not hand over/)).toBeNull();
  });

  it("stays the person's while a trigger uses it", async () => {
    openPage(() => HttpResponse.json({ detail: "Triggers" }, { status: 409 }));
    const dialog = await openGive("acme-release-bot");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    expect((await dialog.findByRole("alert")).textContent).toBe(
      "A trigger uses it. Remove the trigger first.",
    );
    expect(toastSpy).not.toHaveBeenCalled();
    expect(dialog.getByRole("button", { name: "Keep it mine" })).toBeDefined();
  });

  async function giveReleaseBot() {
    const dialog = await openGive("acme-release-bot");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    return dialog;
  }

  it.each([
    [
      "says that it failed when it is still on their list",
      502,
      () => HttpResponse.json([GITHUB]),
      "Couldn't give acme-release-bot to Design. It is still yours. Please try again.",
    ],
    [
      "doesn't know when their list can't be read",
      502,
      () => HttpResponse.json({ detail: "Down" }, { status: 400 }),
      "We couldn't check whether Design got acme-release-bot. Load this page again to see whose it is.",
    ],
    [
      "doesn't know when it was gone before",
      404,
      () => HttpResponse.json([]),
      "We couldn't check whether Design got acme-release-bot. Load this page again to see whose it is.",
    ],
    [
      "says that they lost the role",
      403,
      () => HttpResponse.json([GITHUB]),
      "You're no longer a team admin of Design. It is still yours.",
    ],
  ])("%s", async (_, status, list, words) => {
    openPage(() => {
      server.use(http.get("*/api/integrations/credentials", list));
      return HttpResponse.json({ detail: "No" }, { status });
    });
    const dialog = await giveReleaseBot();
    expect((await dialog.findByRole("alert")).textContent).toBe(words);
    expect(toastSpy).not.toHaveBeenCalled();
  });

  const BOTS_TEAM = (team_id: string) => ({
    ...GITHUB,
    owner_type: "TEAM",
    team_id,
  });

  /** The give fails without an answer; from then on the lists are these. */
  function loseTheAnswer(mine: unknown[], shared: unknown[] | null) {
    return () => {
      server.use(
        http.get("*/api/integrations/credentials", () =>
          HttpResponse.json(mine),
        ),
        http.get("*/api/integrations/shared-credentials", () =>
          shared
            ? HttpResponse.json(shared)
            : HttpResponse.json({ detail: "Down" }, { status: 400 }),
        ),
      );
      return HttpResponse.json({ detail: "Bad gateway" }, { status: 502 });
    };
  }
  const UNKNOWN =
    "We couldn't check whether Design got acme-release-bot. Load this page again to see whose it is.";

  it.each([
    ["it was removed meanwhile", []],
    ["somebody else has it", [BOTS_TEAM("team-other")]],
    ["the team's list can't be read", null],
  ])("isn't taken for given when %s", async (_, shared) => {
    openPage(loseTheAnswer([], shared));
    const dialog = await giveReleaseBot();
    expect((await dialog.findByRole("alert")).textContent).toBe(UNKNOWN);
    expect(toastSpy).not.toHaveBeenCalled();
  });

  /** Closes the dialog that doesn't know, and opens the next one. */
  async function openAgain(dialog: Awaited<ReturnType<typeof openGive>>) {
    await dialog.findByRole("alert");
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await userEvent.click(
      await screen.findByRole("button", { name: "More for acme-release-bot" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Give to a team…" }),
    );
    return within(
      await screen.findByRole("dialog", {
        name: "Give acme-release-bot to Design?",
      }),
    );
  }

  it("still doesn't know, and gives nothing, when it is opened again", async () => {
    // The list on the page is the one from before.
    const sent = openPage(() => {
      const answer = loseTheAnswer([], null)();
      server.use(
        http.get("*/api/integrations/credentials", () =>
          HttpResponse.json({ detail: "Down" }, { status: 400 }),
        ),
      );
      return answer;
    });
    const again = await openAgain(await giveReleaseBot());
    expect(again.getByRole("alert").textContent).toBe(UNKNOWN);
    expect(
      again.getByRole("button", { name: "Give it to Design" }),
    ).toHaveProperty("disabled", true);
    expect(sent).toHaveLength(1);
  });

  it("gives after all once it turns out to be the person's still", async () => {
    let isBack = false;
    const sent = openPage(() => {
      if (isBack) {
        loseTheAnswer([], [BOTS_TEAM(MINE.id)])();
        return HttpResponse.json(BOTS_TEAM(MINE.id));
      }
      const answer = loseTheAnswer([], null)();
      server.use(
        http.get("*/api/integrations/credentials", () =>
          isBack
            ? HttpResponse.json([GITHUB])
            : HttpResponse.json({ detail: "Down" }, { status: 400 }),
        ),
      );
      return answer;
    });
    const dialog = await giveReleaseBot();
    await dialog.findByRole("alert");
    isBack = true;
    const again = await openAgain(dialog);
    const button = await again.findByRole("button", {
      name: "Give it to Design",
    });
    await waitFor(() => expect(button).toHaveProperty("disabled", false));
    expect(again.queryByRole("alert")).toBeNull();
    await userEvent.click(button);
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "acme-release-bot is Design's" }),
      ),
    );
    expect(sent).toHaveLength(2);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("is given when only the answer got lost", async () => {
    openPage(loseTheAnswer([], [BOTS_TEAM(MINE.id)]));
    await giveReleaseBot();
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "acme-release-bot is Design's" }),
      ),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("closes and says so when it turns out on reopening that the team has it", async () => {
    let isBack = false;
    const sent = openPage(() => {
      const answer = loseTheAnswer([], null)();
      server.use(
        http.get("*/api/integrations/credentials", () =>
          isBack
            ? HttpResponse.json([])
            : HttpResponse.json({ detail: "Down" }, { status: 400 }),
        ),
        http.get("*/api/integrations/shared-credentials", () =>
          HttpResponse.json(isBack ? [BOTS_TEAM(MINE.id)] : []),
        ),
      );
      return answer;
    });
    const dialog = await giveReleaseBot();
    await dialog.findByRole("alert");
    expect(toastSpy).not.toHaveBeenCalled();
    isBack = true;
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await userEvent.click(
      await screen.findByRole("button", { name: "More for acme-release-bot" }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Give to a team…" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "acme-release-bot is Design's" }),
      ),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(sent).toHaveLength(1);
  });

  it("opens the service of our catalog again for somebody who would rather sign in", async () => {
    const linear = own("linear-1", "mcp", {
      type: "oauth2",
      title: "MCP: mcp.linear.test",
      service: "linear",
      service_name: "Linear",
      mcp_catalog_entry: "mcp_linear",
    });
    const entry = (name: string, title: string): ProviderMetadata => ({
      name,
      description: title,
      service: name.replace("mcp_", ""),
      service_name: title,
      supported_auth_types: [],
      mcp_server: {
        server_url: `https://${name}.test`,
        connection_mode: "hosted",
        auth_methods: ["oauth"],
      } as ProviderMetadata["mcp_server"],
    });
    openPage(undefined, {
      more: [linear],
      providers: [entry("mcp", "MCP Server"), entry("mcp_linear", "Linear")],
    });
    await userEvent.click(
      await screen.findByRole("button", { name: /^More for .*linear/i }),
    );
    await userEvent.click(
      await screen.findByRole("menuitem", { name: "Give to a team…" }),
    );
    const dialog = within(await screen.findByRole("dialog"));
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    await userEvent.click(
      await dialog.findByRole("link", {
        name: "Sign in with an account made for the team",
      }),
    );
    const connect = within(
      await screen.findByRole("dialog", { name: "Connect a service" }),
    );
    expect(await connect.findByText("For Design")).toBeDefined();
    expect(connect.getByRole("heading", { name: "Linear" })).toBeDefined();
  });

  it("says that there is no team to somebody who is only in General", async () => {
    openPage(undefined, { teams: [GENERAL] });
    const dialog = await openGive("acme-release-bot");
    expect(
      await dialog.findByText(
        "You're only in General, so there is no team to give it to.",
      ),
    ).toBeDefined();
  });

  it.each([
    [
      "This connection stays with the account that made it",
      403,
      "Stays with the account that made it.",
    ],
    [
      "A team or organization holds at most 100 connections; remove one first",
      400,
      "Design holds 100 connections, the most a team can have. Remove one first.",
    ],
  ])("says of the server's “%s”", async (detail, status, words) => {
    openPage(() => HttpResponse.json({ detail }, { status }));
    const dialog = await giveReleaseBot();
    expect((await dialog.findByRole("alert")).textContent).toBe(words);
  });

  describe("to the whole organization", () => {
    beforeEach(() => signInAs(NICHOLAS));

    async function giveToAcme(answer?: () => Response | null) {
      const sent = openPage(answer);
      const dialog = await openGive(NADIA.email);
      await userEvent.click(
        await dialog.findByRole("radio", { name: /^Acme/ }),
      );
      const said = lines(dialog);
      await userEvent.click(
        dialog.getByRole("button", { name: "Give it to Acme" }),
      );
      return { sent, dialog, said };
    }

    it("says who that is, and sends no team", async () => {
      const { sent, said } = await giveToAcme();
      expect(said[0]).toMatch(
        /^The \d+ other members of Acme will act as nadia@acme\.test at GoogleIn any team's workflows and in their own runs\. So will anyone who joins Acme, and the experts you choose\.$/,
      );
      await waitFor(() =>
        expect(sent).toEqual([
          [GOOGLE.id, { team_id: null, confirm_sign_in: true }],
        ]),
      );
    });

    it.each([
      [
        403,
        "No",
        "You're no longer an owner or admin of Acme. It is still yours.",
      ],
      [
        400,
        "A team or organization holds at most 100 connections; remove one first",
        "Acme holds 100 connections, the most it can have. Remove one first.",
      ],
    ])("says why it is refused: %s %s", async (status, detail, words) => {
      const { dialog } = await giveToAcme(() =>
        HttpResponse.json({ detail }, { status }),
      );
      expect((await dialog.findByRole("alert")).textContent).toBe(words);
    });
  });

  const ALONE = {
    teams: [GENERAL, { ...MINE, member_count: 1 }],
    people: [] as (typeof GRACE)[],
  };

  it("speaks to somebody who is alone in the team", async () => {
    openPage(undefined, ALONE);
    const dialog = await openGive(NADIA.email);
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    expect(
      await dialog.findByText(
        "Anyone who joins Design will act as you at Google",
      ),
    ).toBeDefined();
    expect(lines(dialog)[0]).toMatch(
      /In Design's workflows and in their own runs\. So will the experts you choose\. You're the only one in it now\.$/,
    );
  });

  it("does so for a key", async () => {
    openPage(undefined, ALONE);
    const dialog = await openGive("acme-release-bot");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    await waitFor(() =>
      expect(lines(dialog)[0]).toBe(
        "Anyone who joins Design can use it, and the experts you chooseYou're the only one in it now. Nobody can read the key.",
      ),
    );
  });

  const tools = (fields: Partial<CredentialsMetaResponse>) =>
    own("mcp-1", "mcp", {
      type: "oauth2",
      title: "MCP: tools.test",
      service: "tools",
      service_name: "Tools",
      host: "https://tools.test/mcp",
      ...fields,
    });

  it.each([
    [
      "a pasted key",
      tools({ mcp_auth_scheme: "bearer" }),
      "Tools · a key",
      "Nobody can read the key.",
      "Design can only remove it.",
    ],
    [
      "a pasted name and password",
      tools({ mcp_auth_scheme: "basic" }),
      "Tools · a username and password",
      "Nobody can read the password.",
      "Design can only remove it.",
    ],
    [
      "a sign-in to an MCP server",
      tools({}),
      "Tools · signs in as you",
      "Grace and Lee will act as you at Tools",
      "Design can only remove it.",
    ],
    [
      "a sign-in",
      own("linear-1", "linear", {
        type: "oauth2",
        title: "tools.test",
        username: null,
      }),
      "Linear · signs in as you",
      "Grace and Lee will act as you at Linear",
      "Design can only remove it, which signs it out at Linear for everyone.",
    ],
  ])(
    "promises of %s only what removing it does",
    async (_, connection, kind, first, last) => {
      openPage(undefined, { more: [connection] });
      const dialog = await openGive("tools.test");
      expect(dialog.getByText(kind)).toBeDefined();
      await userEvent.click(
        await dialog.findByRole("radio", { name: /^Design/ }),
      );
      expect(await dialog.findByText(first)).toBeDefined();
      expect(dialog.getByText(last)).toBeDefined();
    },
  );

  it("still says that a sign-in for chats doesn't connect the blocks", async () => {
    openPage(undefined, {
      more: [
        tools({
          title: "MCP: mcp.linear.app",
          service: "linear",
          service_name: "Linear",
        }),
      ],
      providers: [
        {
          name: "linear",
          service: "linear",
          description: "Issues",
          supported_auth_types: ["oauth2"],
        },
      ],
    });
    expect(
      await screen.findByText(
        "Linear blocks in workflows need their own connection.",
      ),
    ).toBeDefined();
    expect(screen.getByText("For chats")).toBeDefined();
  });

  it("names an account that isn't an address", async () => {
    const bot = own("github-2", "github", {
      type: "oauth2",
      title: "company-bot",
      username: "company-bot",
      scopes: ["repo"],
    });
    openPage(undefined, { more: [bot] });
    expect(await screen.findByText("Signs in as company-bot")).toBeDefined();
    const dialog = await openGive("company-bot");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    expect(
      await dialog.findByText(
        "Grace and Lee will act as company-bot at GitHub",
      ),
    ).toBeDefined();
  });

  it("offers no other sign-in while it is being given", async () => {
    const answer = Promise.withResolvers<Response>();
    openPage();
    server.use(
      http.post(
        "*/api/integrations/credentials/:id/give",
        () => answer.promise as never,
      ),
    );
    const dialog = await openGive(NADIA.email);
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    expect(await dialog.findByText(/Rather not hand over/)).toBeDefined();
    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    try {
      await waitFor(() =>
        expect(dialog.queryByText(/Rather not hand over/)).toBeNull(),
      );
    } finally {
      answer.resolve(
        HttpResponse.json({ detail: "Triggers" }, { status: 409 }),
      );
    }
    expect(await dialog.findByRole("alert")).toBeDefined();
  });

  it("says why in the server's words when there is no plan for it", async () => {
    const why = "Acme's plan ended on Dec 20. Ask Nadia to renew it.";
    openPage(() => HttpResponse.json({ detail: why }, { status: 402 }));
    const dialog = await giveReleaseBot();
    expect((await dialog.findByRole("alert")).textContent).toBe(why);
  });

  it("has no second try when it can't be told whose it is", async () => {
    openPage(() => {
      server.use(
        http.get("*/api/integrations/credentials", () =>
          HttpResponse.json({ detail: "Down" }, { status: 400 }),
        ),
      );
      return HttpResponse.json({ detail: "Bad gateway" }, { status: 502 });
    });
    const dialog = await giveReleaseBot();
    await dialog.findByRole("alert");
    for (const name of ["Give it to Design", "Change"])
      expect(dialog.getByRole("button", { name })).toHaveProperty(
        "disabled",
        true,
      );
    const closing = dialog
      .getAllByRole("button", { name: "Close" })
      .find((button) => button.textContent === "Close")!;
    await userEvent.click(closing);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("still gives once the plan has stopped, and offers no sign-in", async () => {
    servePlanStopped("none");
    const sent = openPage();
    const dialog = await openGive(NADIA.email);
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    await waitFor(() =>
      expect(dialog.queryByText(/Rather not hand over/)).toBeNull(),
    );
    expect(dialog.queryByText(/plan/)).toBeNull();
    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    await waitFor(() => expect(sent).toHaveLength(1));
  });

  it("says only what a Google account allows", async () => {
    const scopes = ["https://www.googleapis.com/auth/gmail.readonly"];
    openPage(undefined, { google: { ...GOOGLE, scopes } });
    const dialog = await openGive(NADIA.email);
    expect(
      dialog.getByText("Google · signs in as you · without Drive and Calendar"),
    ).toBeDefined();
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    expect(await dialog.findByText("They can read your mail")).toBeDefined();
  });

  it("isn't offered for a sign-in that stays with its account", async () => {
    openPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "More for My ChatGPT" }),
    );
    const give = await screen.findByRole("menuitem", {
      name: "Give to a team…",
    });
    expect(give.getAttribute("aria-disabled")).toBe("true");
    expect(
      screen.getByText("Stays with the account that made it."),
    ).toBeDefined();
    expect(screen.getByRole("menuitem", { name: "Remove" })).toBeDefined();
  });
});
