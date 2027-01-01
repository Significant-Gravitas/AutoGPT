import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  getPostV1ExecuteGraphAgentMockHandler,
  getPostV1ExecuteGraphAgentResponseMock,
} from "@/app/api/__generated__/endpoints/graphs/graphs.msw";
import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2GetLibraryAgentResponseMock } from "@/app/api/__generated__/endpoints/library/library.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import {
  DESIGN,
  GENERAL,
  ORG_ID,
} from "@/app/(platform)/teams/__tests__/fixtures";
import {
  GOOGLE,
  connection,
  servePlanStopped,
} from "@/app/(platform)/teams/[teamId]/__tests__/experts";
import {
  ELENA,
  GRACE,
  NADIA,
  serveTeam,
  signInAs,
  signOut,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import { server } from "@/mocks/mock-server";
import CredentialsProvider from "@/providers/agent-credentials/credentials-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { RunAgentModal } from "../components/NewAgentLibraryView/components/modals/RunAgentModal/RunAgentModal";

const toastSpy = vi.hoisted(() => vi.fn(() => ({ dismiss: vi.fn() })));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast: toastSpy,
}));

vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(() => null),
  openOAuthPopup: vi.fn(() => ({
    promise: Promise.resolve({ code: "a-code", state: "a-state" }),
    cleanup: { abort: vi.fn() },
    popupBlocked: false,
    fallbackBlocked: false,
  })),
}));

const RUN_BY_ME: TeamResponse = { ...DESIGN, is_team_admin: true };
const GMAIL = "https://www.googleapis.com/auth/gmail.readonly";
const CALENDAR = "https://www.googleapis.com/auth/calendar";

interface Workflow {
  provider?: string;
  type?: SharedCredentialMeta["type"];
  scopes?: string[];
  team?: TeamResponse;
  shared?: SharedCredentialMeta[];
  isUnread?: boolean;
  isTrigger?: boolean;
  /** What the server makes of the new connection. */
  made?: Partial<SharedCredentialMeta>;
  /** Before the team's list is answered once it was given. */
  beforeGivenIsListed?: () => Promise<void>;
  /** The same for the person's own list, which has it until then. */
  beforeGivenIsGone?: () => Promise<void>;
}

/** The run form of one of the team's workflows, on a server that connects and
 *  gives. */
async function openRunForm({
  provider = "stripe",
  type = "api_key",
  scopes,
  team = RUN_BY_ME,
  shared = [],
  isUnread = false,
  isTrigger = false,
  made,
  beforeGivenIsListed,
  beforeGivenIsGone,
}: Workflow = {}) {
  serveTeam({ team });
  const started: { credentials_inputs?: Record<string, { id: string }> }[] = [];
  const gave: unknown[] = [];
  const theirs = [...shared];
  let mine: unknown[] = [];
  const fresh = connection("new-1", provider, {
    type,
    title: "Sales pipeline",
    owner_type: team.is_default ? "ORG" : "TEAM",
    ...made,
  });
  const { owner_type: _owner, team_id: _team, ...own } = fresh;
  function connect() {
    mine = [own];
    return HttpResponse.json({ ...own, made_new: true });
  }
  server.use(
    getGetV2ListWorkspacesMockHandler([GENERAL, team]),
    getGetV1ListProvidersMockHandler(
      ["stripe", "google", "mcp"].map((name) => ({
        name,
        service: name,
        description: name,
        supported_auth_types: ["oauth2", "api_key"],
      })),
    ),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", async () => {
      if (gave.length > 0) await beforeGivenIsGone?.();
      return HttpResponse.json(mine);
    }),
    http.get("*/api/integrations/shared-credentials", async () => {
      if (isUnread)
        return HttpResponse.json({ detail: "Down" }, { status: 400 });
      if (gave.length > 0) await beforeGivenIsListed?.();
      return HttpResponse.json(theirs);
    }),
    http.get("*/api/integrations/shared-credentials/sign-in-scopes", () =>
      HttpResponse.json([
        { provider, scopes: scopes ?? [], work_there: "needs_these" },
      ]),
    ),
    http.get("*/api/integrations/:provider/login", () =>
      HttpResponse.json({
        login_url: "https://service.test",
        state_token: "a",
      }),
    ),
    http.post("*/api/integrations/:provider/callback", connect),
    http.post("*/api/integrations/:provider/credentials", connect),
    http.post(
      "*/api/integrations/credentials/:id/give",
      async ({ request, params }) => {
        gave.push([params.id, await request.json()]);
        mine = [];
        theirs.push(fresh);
        return HttpResponse.json({ given: true, credential: fresh });
      },
    ),
    getPostV1ExecuteGraphAgentMockHandler(async ({ request }) => {
      started.push((await request.json()) as (typeof started)[number]);
      return getPostV1ExecuteGraphAgentResponseMock({ id: "new-run" });
    }),
  );
  const agent = getGetV2GetLibraryAgentResponseMock({
    id: "library-agent",
    graph_id: "graph-1",
    graph_version: 1,
    organization_id: ORG_ID,
    team_id: team.id,
    can_access_graph: true,
    input_schema: { type: "object", properties: {} },
    credentials_input_schema: {
      type: "object",
      properties: {
        needed: {
          credentials_provider: [provider],
          credentials_types: [type],
          credentials_scopes: scopes,
          title: "Credentials",
          type: "object",
          properties: {
            id: { title: "Id", type: "string" },
            provider: { const: provider, type: "string" },
            type: { const: type, type: "string" },
          },
          required: ["id", "provider", "type"],
        },
      },
      required: ["needed"],
    },
    has_external_trigger: isTrigger,
    trigger_setup_info: isTrigger
      ? {
          provider,
          config_schema: { type: "object", properties: {} },
          credentials_input_name: "needed",
        }
      : null,
    has_human_in_the_loop: false,
    recommended_schedule_cron: null,
  });
  render(
    <CredentialsProvider>
      <NuqsTestingAdapter hasMemory>
        <RunAgentModal agent={agent} triggerSlot={<button>Open</button>} />
      </NuqsTestingAdapter>
    </CredentialsProvider>,
  );
  await userEvent.click(screen.getByRole("button", { name: "Open" }));
  await screen.findByText("It runs with these connections.");
  return { started, gave };
}

async function openConnecting(button = "Connect for Design") {
  await userEvent.click(await screen.findByRole("button", { name: button }));
  const heading = await screen.findByRole("heading", {
    name: "Connect a service",
  });
  return within(heading.closest<HTMLElement>('[role="dialog"]')!);
}

async function connectKey() {
  const dialog = await openConnecting();
  await userEvent.type(await dialog.findByLabelText("Name"), "Sales pipeline");
  await userEvent.type(dialog.getByLabelText("API key"), "a-key-to-test-with");
  await userEvent.click(
    dialog.getByRole("button", { name: "Connect for Design" }),
  );
}

async function missing(name = "Stripe") {
  return within(await screen.findByRole("region", { name }));
}

describe("Connecting for the team from a run", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  it("gives the team what its workflow needs, and runs with it", async () => {
    const { started, gave } = await openRunForm();
    await connectKey();
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Design's, Sales pipeline",
      }),
    ).toBeDefined();
    expect(gave).toEqual([
      ["new-1", { team_id: DESIGN.id, confirm_sign_in: true }],
    ]);
    await waitFor(() => expect(toastSpy).toHaveBeenCalledTimes(1));
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Design has Stripe",
        description: "This workflow can run with it.",
      }),
    );

    const start = screen.getByRole("button", { name: "Start Task" });
    await waitFor(() => expect(start.hasAttribute("disabled")).toBe(false));
    await userEvent.click(start);
    await waitFor(() => expect(started).toHaveLength(1));
    expect(started[0].credentials_inputs?.needed.id).toBe("new-1");
  });

  it("never takes it for a deleted one while it changes hands", async () => {
    let list = () => {};
    const held = new Promise<void>((resolve) => {
      list = resolve;
    });
    const { gave } = await openRunForm({ beforeGivenIsListed: () => held });
    const seen: string[] = [];
    const watch = new MutationObserver(() => {
      if (/no longer|deleted|removed/i.test(document.body.textContent ?? ""))
        seen.push(document.body.textContent ?? "");
    });
    watch.observe(document.body, { childList: true, subtree: true });
    await connectKey();
    await waitFor(() => expect(gave).toHaveLength(1));
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Yours, Sales pipeline",
      }),
    ).toBeDefined();
    list();
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Design's, Sales pipeline",
      }),
    ).toBeDefined();
    watch.disconnect();
    expect(seen).toEqual([]);
  });

  it("is the team's as soon as it is on the team's list", async () => {
    let list = () => {};
    const held = new Promise<void>((resolve) => {
      list = resolve;
    });
    await openRunForm({ beforeGivenIsGone: () => held });
    await connectKey();
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Design's, Sales pipeline",
      }),
    ).toBeDefined();
    list();
    await waitFor(() => expect(toastSpy).toHaveBeenCalled());
  });

  it("offers only what the workflow's step can use", async () => {
    await openRunForm();
    const dialog = await openConnecting();
    expect(await dialog.findByLabelText("API key")).toBeDefined();
    expect(dialog.queryByRole("tab")).toBeNull();
  });

  it("says what a sign-in left out, and still asks for it", async () => {
    await openRunForm({
      provider: "google",
      type: "oauth2",
      scopes: [GMAIL, CALENDAR],
      made: { scopes: [GMAIL], username: "design@acme.test", title: null },
    });
    const dialog = await openConnecting();
    await userEvent.click(
      await dialog.findByRole("button", { name: "Sign in for Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Design has Google, without Calendar",
          description: "This workflow still needs Calendar.",
        }),
      ),
    );
    const block = await missing("Google");
    expect(
      await block.findByText("Design's Google is connected without Calendar."),
    ).toBeDefined();
    expect(
      block.getByRole("button", { name: "Connect for Design" }),
    ).toBeDefined();
  });

  it("mends a sign-in of the team's that allows too little", async () => {
    await openRunForm({
      provider: "google",
      type: "oauth2",
      scopes: [GMAIL, CALENDAR],
      shared: [{ ...GOOGLE, scopes: [GMAIL] }],
      made: {
        scopes: [GMAIL, CALENDAR],
        username: "team@acme.test",
        title: null,
      },
    });
    const dialog = await openConnecting();
    await userEvent.click(
      await dialog.findByRole("button", { name: "Sign in for Design" }),
    );
    expect(
      await screen.findByRole("button", {
        name: "Google: Design's, team@acme.test",
      }),
    ).toBeDefined();
  });

  it("is for the organization in General", async () => {
    signInAs(ELENA);
    const { gave } = await openRunForm({ team: GENERAL });
    const dialog = await openConnecting("Connect for Acme");
    await userEvent.type(
      await dialog.findByLabelText("Name"),
      "Sales pipeline",
    );
    await userEvent.type(
      dialog.getByLabelText("API key"),
      "a-key-to-test-with",
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Connect for Acme" }),
    );
    await waitFor(() =>
      expect(gave).toEqual([
        ["new-1", { team_id: null, confirm_sign_in: true }],
      ]),
    );
    expect(
      await screen.findByRole("button", {
        name: "Stripe: Acme's, Sales pipeline",
      }),
    ).toBeDefined();
  });

  it("isn't offered to somebody who may not", async () => {
    signInAs(GRACE);
    await openRunForm({ team: DESIGN });
    const block = await missing();
    expect(
      await block.findByText("Design hasn't connected it. Nadia Rahman can."),
    ).toBeDefined();
    expect(block.queryByRole("button", { name: /^Connect for/ })).toBeNull();
  });

  it("isn't offered to an admin who isn't in the team", async () => {
    signInAs(ELENA);
    await openRunForm({ team: { ...RUN_BY_ME, is_member: false } });
    const block = await missing();
    expect(await block.findByText("Design hasn't connected it.")).toBeDefined();
    expect(block.queryByRole("button", { name: /^Connect for/ })).toBeNull();
  });

  it("isn't offered where another organization is open", async () => {
    const opened = openRunForm();
    const acme = useOrgTeamStore.getState().orgs[0];
    useOrgTeamStore.setState({
      orgs: [acme, { ...acme, id: "org-other", name: "Other" }],
      activeOrgID: "org-other",
    });
    await opened;
    const block = await missing();
    expect(
      await block.findByRole("button", { name: "Connect my own Stripe" }),
    ).toBeDefined();
    expect(block.queryByRole("button", { name: /^Connect for/ })).toBeNull();
  });

  it.each([
    ["a trigger is registered with it", { isTrigger: true }],
    ["the team's couldn't be read", { isUnread: true }],
    ["it is an MCP server's", { provider: "mcp", type: "oauth2" }],
    ["its host belongs to the step", { type: "host_scoped" }],
  ] satisfies [string, Workflow][])(
    "isn't offered where %s",
    async (_, workflow) => {
      await openRunForm(workflow);
      await screen.findByRole("button", { name: /^Connect my own/ });
      // Until it is known what they may do.
      await waitFor(() =>
        expect(screen.queryByText(/Nadia Rahman can/)).toBeNull(),
      );
      expect(screen.queryByRole("button", { name: /^Connect for/ })).toBeNull();
    },
  );

  it("is off once the plan has stopped", async () => {
    servePlanStopped();
    await openRunForm();
    const button = await screen.findByRole("button", {
      name: "Connect for Design",
    });
    await waitFor(() => expect(button.hasAttribute("disabled")).toBe(true));
  });
});
