import { describe, expect, test, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";

import {
  getGetV2CheckLocalPcExecutorOauthAppMockHandler200,
  getGetV2CheckMcpSignInMockHandler200,
  getGetV2ListOauthAppsMockHandler200,
  getPostV2RegisterOauthAppMockHandler201,
} from "@/app/api/__generated__/endpoints/admin/admin.msw";
import type { CreateOAuthAppRequest } from "@/app/api/__generated__/models/createOAuthAppRequest";
import type { MCPSignInCheck } from "@/app/api/__generated__/models/mCPSignInCheck";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import OAuthAppsPage from "../page";
import {
  listOf,
  makeApp,
  MCP_SERVER_URL,
  NO_MCP_APP,
  NO_MCP_APP_CHECK,
  READY_CHECK,
  READY_MCP_CHECK,
  serve,
} from "./fixtures";

const { withRoleAccess } = vi.hoisted(() => {
  const authorize = vi.fn(async (component: unknown) => component);
  return { withRoleAccess: vi.fn(async () => authorize) };
});

vi.mock("@/lib/withRoleAccess", () => ({ withRoleAccess }));

function card() {
  return screen.getByRole("region", { name: "MCP sign-in" });
}

const REGISTER = { name: "Register an app for MCP clients" };
const NO_BASE_URL =
  "PLATFORM_BASE_URL is not set, so this deployment tells clients its MCP server is at https://platform.agpt.co/api/v2/mcp/";
const REGISTER_THEMSELVES =
  /^MCP clients can register themselves to sign in, so they need no client ID/;
const NEEDS_AN_APP = /^A client that can't register itself needs an app/;
const METADATA_DOCUMENTS =
  /^Claude, ChatGPT and Claude Code sign in with a metadata document, so they need no client ID/;

describe("MCP sign-in card", () => {
  test("names the apps a client can sign in through and where clients connect", async () => {
    serve({ mcp: READY_MCP_CHECK });

    render(await OAuthAppsPage());

    expect(await screen.findByText("Claude Code (claude-code)")).toBeDefined();
    expect(within(card()).getByText("Ready")).toBeDefined();
    expect(within(card()).getByText(MCP_SERVER_URL)).toBeDefined();
    expect(within(card()).queryByRole("button", REGISTER)).toBeNull();
    expect(
      within(card()).queryByText("They can still connect with an API key."),
    ).toBeNull();
    expect(within(card()).queryByText(REGISTER_THEMSELVES)).toBeNull();
  });

  test("is ready with no app when clients may register themselves, and offers an app for the ones that can't", async () => {
    serve({
      mcp: {
        ...NO_MCP_APP_CHECK,
        self_registration: true,
        problems: [],
        notes: ["Claude Code (claude-code) is turned off"],
      },
    });

    render(await OAuthAppsPage());

    expect(await screen.findByText(REGISTER_THEMSELVES)).toBeDefined();
    expect(within(card()).getByText("Ready")).toBeDefined();
    expect(within(card()).getByText(NEEDS_AN_APP)).toBeDefined();
    expect(
      within(card()).getByText("Claude Code (claude-code) is turned off"),
    ).toBeDefined();
    expect(within(card()).getByRole("button", REGISTER)).toBeDefined();
    expect(
      within(card()).queryByText("They can still connect with an API key."),
    ).toBeNull();
  });

  test("is ready with no app when clients may sign in with a metadata document", async () => {
    serve({
      mcp: { ...NO_MCP_APP_CHECK, metadata_documents: true, problems: [] },
    });

    render(await OAuthAppsPage());

    expect(await screen.findByText(METADATA_DOCUMENTS)).toBeDefined();
    expect(within(card()).getByText("Ready")).toBeDefined();
    expect(
      within(card()).getByText(
        /^A client that can't use a metadata document needs an app/,
      ),
    ).toBeDefined();
    expect(within(card()).queryByText(REGISTER_THEMSELVES)).toBeNull();
  });

  test("names both ways in when there is an app and clients may register themselves", async () => {
    serve({ mcp: { ...READY_MCP_CHECK, self_registration: true } });

    render(await OAuthAppsPage());

    expect(await screen.findByText(REGISTER_THEMSELVES)).toBeDefined();
    expect(within(card()).getByText("Claude Code (claude-code)")).toBeDefined();
    expect(within(card()).queryByText(NEEDS_AN_APP)).toBeNull();
    expect(within(card()).queryByRole("button", REGISTER)).toBeNull();
  });

  test("lists what stops sign-in, the nearest app and the permissions an app needs", async () => {
    serve({
      mcp: {
        ...NO_MCP_APP_CHECK,
        problems: [NO_BASE_URL, NO_MCP_APP],
        notes: ["Claude Code (claude-code) is turned off"],
      },
    });

    render(await OAuthAppsPage());

    expect(await screen.findByText(NO_MCP_APP)).toBeDefined();
    expect(within(card()).getByText(NO_BASE_URL)).toBeDefined();
    expect(within(card()).getByText("Can't sign in")).toBeDefined();
    expect(within(card()).queryByText("Ready")).toBeNull();
    expect(within(card()).queryByText(NEEDS_AN_APP)).toBeNull();
    expect(
      within(card()).getByText("They can still connect with an API key."),
    ).toBeDefined();
    expect(
      within(card()).getByText("Claude Code (claude-code) is turned off"),
    ).toBeDefined();
    const needed = within(card()).getByRole("list", {
      name: "Permissions MCP clients ask for",
    });
    expect(
      within(needed)
        .getAllByRole("listitem")
        .map((item) => item.textContent),
    ).toEqual(["READ_LIBRARY", "RUN_AGENT"]);
    expect(within(card()).getByRole("button", REGISTER)).toBeDefined();
  });

  test("keeps naming a ready app, without offering another, when only the deployment stops sign-in", async () => {
    serve({ mcp: { ...READY_MCP_CHECK, problems: [NO_BASE_URL] } });

    render(await OAuthAppsPage());

    expect(await screen.findByText(NO_BASE_URL)).toBeDefined();
    expect(within(card()).getByText("Can't sign in")).toBeDefined();
    expect(within(card()).getByText("Claude Code (claude-code)")).toBeDefined();
    expect(within(card()).queryByRole("button", REGISTER)).toBeNull();
  });

  test("opens the register form with the MCP permissions ticked, and turns ready once the app is registered", async () => {
    let mcp: MCPSignInCheck = NO_MCP_APP_CHECK;
    const bodies: CreateOAuthAppRequest[] = [];
    server.use(
      getGetV2ListOauthAppsMockHandler200(listOf([])),
      getGetV2CheckLocalPcExecutorOauthAppMockHandler200(READY_CHECK),
      getGetV2CheckMcpSignInMockHandler200(() => mcp),
      getPostV2RegisterOauthAppMockHandler201(async ({ request }) => {
        bodies.push((await request.json()) as CreateOAuthAppRequest);
        mcp = READY_MCP_CHECK;
        return {
          ...makeApp({ name: "Claude Code", client_id: "claude-code" }),
          client_secret: null,
        };
      }),
    );

    render(await OAuthAppsPage());
    await userEvent.click(await screen.findByRole("button", REGISTER));
    const dialog = await screen.findByRole("dialog");

    expect(
      within(dialog).getAllByRole("checkbox", { checked: true }),
    ).toHaveLength(2);
    expect(
      within(dialog).getByRole("checkbox", {
        name: "Read Library",
        checked: true,
      }),
    ).toBeDefined();
    expect(
      within(dialog).getByRole("checkbox", {
        name: "Run Agent",
        checked: true,
      }),
    ).toBeDefined();

    await userEvent.type(within(dialog).getByLabelText("Name"), "Claude Code");
    await userEvent.type(
      within(dialog).getByLabelText("Redirect URIs, one per line"),
      "http://localhost:8765/callback",
    );
    const submit = within(dialog).getByRole("button", { name: "Register app" });
    await waitFor(() => expect(submit).toHaveProperty("disabled", false));
    await userEvent.click(submit);
    await userEvent.click(
      await within(dialog).findByRole("button", { name: "Done" }),
    );

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(bodies).toEqual([
      {
        name: "Claude Code",
        redirect_uris: ["http://localhost:8765/callback"],
        scopes: ["READ_LIBRARY", "RUN_AGENT"],
        is_public: false,
      },
    ]);
    expect(await within(card()).findByText("Ready")).toBeDefined();
    expect(within(card()).queryByRole("button", REGISTER)).toBeNull();
  });

  test("shows a skeleton while checking and an error card when the check fails", async () => {
    serve();
    server.use(
      http.get("/api/proxy/api/internal/oauth/admin/mcp", () =>
        HttpResponse.json({ detail: "Database unavailable" }, { status: 500 }),
      ),
    );

    render(await OAuthAppsPage());

    expect(screen.getByTestId("mcp-sign-in-card-loading")).toBeDefined();
    expect(
      await screen.findByText(/retrieving the MCP sign-in check/),
    ).toBeDefined();
  });
});
