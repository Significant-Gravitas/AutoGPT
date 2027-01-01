import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { ProviderMetadataSupportedAuthTypesItem } from "@/app/api/__generated__/models/providerMetadataSupportedAuthTypesItem";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  cleanup,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL, ORG_ID } from "../../__tests__/fixtures";
import { STRIPE, renderExpertsTab, serveTeamExperts } from "./experts";
import { NADIA, serveTeam, signInAs, signOut } from "./place";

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

type Way = ProviderMetadataSupportedAuthTypesItem;
type Form = ReturnType<typeof within>;

const RUN_BY_ME = { ...DESIGN, is_team_admin: true };

/** A connection that is only made once `answer()` is called. */
function serveSlowly(id: string) {
  const made = {
    id,
    provider: id,
    service: id,
    type: "api_key",
    title: "New",
    made_new: true,
  };
  let isMade = false;
  const given: unknown[] = [];
  // The organization of each request that makes one.
  const madeIn: (string | null)[] = [];
  let answer = () => {};
  const answered = new Promise<void>((resolve) => {
    answer = resolve;
  });
  async function make({ request }: { request: Request }) {
    madeIn.push(request.headers.get("X-Org-Id"));
    await answered;
    isMade = true;
    return HttpResponse.json(made);
  }
  server.use(
    http.get("*/api/integrations/credentials", () =>
      HttpResponse.json(isMade ? [made] : []),
    ),
    http.post("*/api/integrations/:provider/credentials", make),
    http.post("*/api/mcp/token", make),
    http.post("*/api/mcp/discover-tools", () =>
      HttpResponse.json({
        tools: [],
        server_name: null,
        protocol_version: null,
      }),
    ),
    http.post("*/api/integrations/:provider/device-auth/initiate", () =>
      HttpResponse.json({
        state_token: "a-state",
        user_code: "a-code",
        verification_url: "https://service.test/device",
        expires_in: 600,
        interval: 1,
      }),
    ),
    http.post("*/api/integrations/:provider/device-auth/poll", async (info) => {
      await make(info);
      return HttpResponse.json({ status: "approved", credentials: made });
    }),
    http.post("*/api/integrations/credentials/:id/give", ({ params }) => {
      given.push(params.id);
      return HttpResponse.json({ given: true, credential: STRIPE });
    }),
  );
  return { answer: () => answer(), given, made, madeIn };
}

/** Holds back the person's own list until it is answered. */
function holdOwnList(read: () => unknown[]) {
  let answer = () => {};
  const answered = new Promise<void>((resolve) => {
    answer = resolve;
  });
  server.use(
    http.get("*/api/integrations/credentials", async () => {
      await answered;
      return HttpResponse.json(read());
    }),
  );
  return {
    answer: () => answer(),
    /** Long enough after it for a form that went on to ask the server. */
    settled: () => new Promise((resolve) => setTimeout(resolve, 1500)),
  };
}

function openAnotherOrganization() {
  useOrgTeamStore.setState(({ orgs }) => ({
    orgs: [...orgs, { ...orgs[0], id: "org-elsewhere", name: "Elsewhere" }],
    activeOrgID: "org-elsewhere",
    activeTeamID: null,
  }));
}

async function openService(id: string, ways: Way[]) {
  serveTeam({ team: RUN_BY_ME });
  serveTeamExperts({ connections: [STRIPE] });
  server.use(
    getGetV1ListProvidersMockHandler([
      { name: id, service: id, description: "", supported_auth_types: ways },
    ]),
    getGetV2ListWorkspacesMockHandler([GENERAL, RUN_BY_ME]),
  );
  renderExpertsTab();
  return reopen(id);
}

async function reopen(id: string) {
  await userEvent.click(
    await screen.findByRole("button", { name: "Connect for Design" }),
  );
  const dialog = within(await screen.findByRole("dialog"));
  await userEvent.click(
    await dialog.findByRole("button", { name: new RegExp(`^${id}`, "i") }),
  );
  return dialog;
}

async function saveKey(form: Form, button = "Connect for Design") {
  await userEvent.type(await form.findByLabelText("Name"), "New");
  await userEvent.type(
    form.getByLabelText("API key", { selector: "input" }),
    "a-key-to-test-with",
  );
  await userEvent.click(form.getByRole("button", { name: button }));
}

async function saveLogin(form: Form) {
  await userEvent.type(await form.findByLabelText("Name"), "New");
  await userEvent.type(form.getByLabelText("Username"), "design");
  await userEvent.type(form.getByLabelText("Password"), "a-word-to-test-with");
  await userEvent.click(
    form.getByRole("button", { name: "Connect for Design" }),
  );
}

async function saveMCPToken(form: Form) {
  await userEvent.type(
    await form.findByLabelText("Server URL"),
    "https://tools.test/mcp",
  );
  await userEvent.click(
    form.getByRole("button", { name: "Use an API token instead" }),
  );
  await userEvent.type(await form.findByLabelText(/token/i), "a-token");
  await userEvent.click(
    form.getByRole("button", { name: "Connect for Design" }),
  );
}

async function signInWithCode(form: Form) {
  await userEvent.click(
    await form.findByRole("button", { name: /^Connect Codely/i }),
  );
}

const isOff = (element: HTMLElement) => element.hasAttribute("disabled");

const said = () =>
  (toastSpy.mock.calls as unknown as [{ title: string }][]).map(
    ([{ title }]) => title,
  );

const STILL_YOURS = {
  title: "Connected, but it is still only yours",
  description: "It is on your own list.",
  duration: Infinity,
};

// A sign-in in a window is in keep-ones-own-connection.test.tsx.
describe("From pressing Connect to the team having it", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  it.each<[string, string, Way[], (form: Form) => Promise<void>]>([
    ["a key", "hubspot", ["api_key", "user_password"], saveKey],
    ["a username and password", "postmark", ["user_password"], saveLogin],
    ["a token for an MCP server", "mcp", ["api_key"], saveMCPToken],
    ["a sign-in with a code", "codely", ["device_code"], signInWithCode],
  ])(
    "leaves nothing to change while %s is on its way",
    async (_, id, ways, connect) => {
      const { answer, given } = serveSlowly(id);
      const form = await openService(id, ways);
      await connect(form);
      await waitFor(() =>
        expect(isOff(form.getByRole("button", { name: "Change" }))).toBe(true),
      );
      expect(
        isOff(form.getByRole("button", { name: "Back to services" })),
      ).toBe(true);
      expect(form.queryAllByRole("tab").map(isOff)).toEqual(
        ways.length > 1 ? [true, true] : [],
      );
      expect(given).toEqual([]);

      answer();
      await waitFor(() => expect(given).toEqual([id]), { timeout: 5000 });
    },
  );

  it("lets go of the choice when it couldn't be connected", async () => {
    serveSlowly("hubspot");
    server.use(
      http.post("*/api/integrations/:provider/credentials", () =>
        HttpResponse.json({ detail: "Not a key" }, { status: 400 }),
      ),
    );
    const form = await openService("hubspot", ["api_key", "user_password"]);
    await saveKey(form);
    await waitFor(() => expect(said()).toEqual(["Couldn't save API key"]));
    await waitFor(() =>
      expect(isOff(form.getByRole("button", { name: "Change" }))).toBe(false),
    );
    expect(form.getAllByRole("tab").some(isOff)).toBe(false);
  });

  it("gives nothing once the dialog was closed", async () => {
    const { answer, given } = serveSlowly("hubspot");
    await saveKey(await openService("hubspot", ["api_key"]));
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    answer();
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining(STILL_YOURS),
      ),
    );
    expect(said()).toHaveLength(1);
    expect(given).toEqual([]);
  });

  it("gives nothing to a dialog that was opened again, and leaves it open", async () => {
    const { answer, given } = serveSlowly("hubspot");
    await saveKey(await openService("hubspot", ["api_key"]));
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await reopen("hubspot");
    answer();
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining(STILL_YOURS),
      ),
    );
    expect(given).toEqual([]);
    expect(screen.getByRole("dialog")).toBeDefined();
  });

  it("leaves a dialog open that was opened again after connecting for oneself", async () => {
    const { answer, given } = serveSlowly("hubspot");
    const form = await openService("hubspot", ["api_key"]);
    await userEvent.click(await form.findByRole("button", { name: "Change" }));
    await userEvent.click(form.getByRole("radio", { name: /^Just you/ }));
    await saveKey(form, "Save API key");
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await reopen("hubspot");
    answer();
    await waitFor(() => expect(said()).toEqual(["API key saved"]));
    expect(given).toEqual([]);
    expect(screen.getByRole("dialog")).toBeDefined();
  });

  it("doesn't take a new key for an old one when their list comes late", async () => {
    const { answer, given, made, madeIn } = serveSlowly("hubspot");
    const list = holdOwnList(() => (madeIn.length > 0 ? [made] : []));
    answer();
    try {
      const form = await openService("hubspot", ["api_key"]);
      await saveKey(form);
      await waitFor(() =>
        expect(isOff(form.getByRole("button", { name: "Change" }))).toBe(true),
      );
      expect(madeIn).toEqual([]);
    } finally {
      list.answer();
    }
    await waitFor(() => expect(given).toEqual(["hubspot"]));
  });

  // The last two stop with the dialog, so they make nothing at all.
  it.each<[string, string, Way[], (form: Form) => Promise<void>, string[]]>([
    ["a key", "hubspot", ["api_key"], saveKey, [ORG_ID]],
    [
      "a username and password",
      "postmark",
      ["user_password"],
      saveLogin,
      [ORG_ID],
    ],
    ["a token for an MCP server", "mcp", ["api_key"], saveMCPToken, []],
    ["a sign-in with a code", "codely", ["device_code"], signInWithCode, []],
  ])(
    "keeps %s in the organization it was sent from, and gives it to nobody, when another is opened meanwhile",
    async (_, id, ways, connect, organizations) => {
      const { answer, given, made, madeIn } = serveSlowly(id);
      const list = holdOwnList(() => (madeIn.length > 0 ? [made] : []));
      answer();
      try {
        await connect(await openService(id, ways));
        await userEvent.keyboard("{Escape}");
        await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
        act(openAnotherOrganization);
      } finally {
        list.answer();
      }
      if (organizations.length === 0) await list.settled();
      await waitFor(() => expect(madeIn).toEqual(organizations));
      if (organizations.length > 0)
        await waitFor(() =>
          expect(toastSpy).toHaveBeenCalledWith(
            expect.objectContaining(STILL_YOURS),
          ),
        );
      expect(given).toEqual([]);
    },
  );

  it("gives nothing once the page was left", async () => {
    const { answer, given } = serveSlowly("hubspot");
    await saveKey(await openService("hubspot", ["api_key"]));
    cleanup();
    answer();
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining(STILL_YOURS),
      ),
    );
    expect(given).toEqual([]);
  });
});
