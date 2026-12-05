import { describe, expect, test, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";

import {
  getGetV2CheckLocalPcExecutorOauthAppMockHandler200,
  getGetV2CheckMcpSignInMockHandler200,
  getGetV2ListOauthAppsMockHandler200,
  getPostV2RegisterLocalPcExecutorOauthAppMockHandler200,
} from "@/app/api/__generated__/endpoints/admin/admin.msw";
import type { RegistrationCheck } from "@/app/api/__generated__/models/registrationCheck";
import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";

import OAuthAppsPage from "../page";
import {
  EXECUTOR_CLIENT_ID,
  listOf,
  makeApp,
  READY_CHECK,
  READY_MCP_CHECK,
  serve,
  UNREGISTERED_CHECK,
} from "./fixtures";

const { withRoleAccess } = vi.hoisted(() => {
  const authorize = vi.fn(async (component: unknown) => component);
  return { withRoleAccess: vi.fn(async () => authorize) };
});

vi.mock("@/lib/withRoleAccess", () => ({ withRoleAccess }));

function card() {
  return screen.getByRole("region", { name: "Local PC sign-in" });
}

const REGISTER = { name: "Register the Local PC app" };

describe("Local PC sign-in card", () => {
  test("says a computer can sign in", async () => {
    serve({ check: READY_CHECK });

    render(await OAuthAppsPage());

    expect(
      await screen.findByText(
        "Computers can sign in to this deployment as a Local PC.",
      ),
    ).toBeDefined();
    expect(within(card()).getByText("Ready")).toBeDefined();
    expect(within(card()).queryByRole("list")).toBeNull();
    expect(within(card()).queryByRole("button", REGISTER)).toBeNull();
  });

  test("flags notes on an app that can still sign a computer in", async () => {
    serve({
      check: {
        ...READY_CHECK,
        notes: ["it may also request READ_GRAPH"],
      },
    });

    render(await OAuthAppsPage());

    expect(
      await screen.findByText(
        "Computers can sign in to this deployment as a Local PC.",
      ),
    ).toBeDefined();
    expect(within(card()).getByText("Check the notes")).toBeDefined();
    expect(within(card()).queryByText("Ready")).toBeNull();
    expect(
      within(card()).getByText("it may also request READ_GRAPH"),
    ).toBeDefined();
    expect(within(card()).queryByRole("button", REGISTER)).toBeNull();
  });

  test("lists what stops sign-in and points at the list instead of offering to register", async () => {
    serve({
      check: {
        client_id: EXECUTOR_CLIENT_ID,
        registered: true,
        problems: ["it is turned off"],
        notes: [],
      },
    });

    render(await OAuthAppsPage());

    expect(await screen.findByText("it is turned off")).toBeDefined();
    expect(within(card()).getByText("Can't sign in")).toBeDefined();
    expect(
      within(card()).getByText(
        "Correct it from that app's row in the list below.",
      ),
    ).toBeDefined();
    expect(within(card()).queryByRole("button", REGISTER)).toBeNull();
  });

  test("says to delete and register again when no edit can correct the app", async () => {
    serve({
      check: {
        client_id: EXECUTOR_CLIENT_ID,
        registered: true,
        problems: ["it lacks the grant type refresh_token"],
        must_reregister: true,
        notes: [],
      },
    });

    render(await OAuthAppsPage());

    expect(
      await screen.findByText("it lacks the grant type refresh_token"),
    ).toBeDefined();
    expect(
      within(card()).getByText(
        /Editing the app can't correct this\. Delete that app in the list below, then register it again here\./,
      ),
    ).toBeDefined();
    expect(
      within(card()).queryByText(
        "Correct it from that app's row in the list below.",
      ),
    ).toBeNull();
    expect(within(card()).queryByRole("button", REGISTER)).toBeNull();
  });

  test("registers the app when it is missing, then shows the new state and the app", async () => {
    let check: RegistrationCheck = UNREGISTERED_CHECK;
    let registered = false;
    const posts: string[] = [];
    server.use(
      getGetV2CheckMcpSignInMockHandler200(READY_MCP_CHECK),
      getGetV2CheckLocalPcExecutorOauthAppMockHandler200(() => check),
      getGetV2ListOauthAppsMockHandler200(() =>
        listOf(
          registered
            ? [
                makeApp({
                  name: "AutoGPT Local PC",
                  client_id: EXECUTOR_CLIENT_ID,
                }),
              ]
            : [],
        ),
      ),
      getPostV2RegisterLocalPcExecutorOauthAppMockHandler200(({ request }) => {
        posts.push(request.method);
        registered = true;
        check = READY_CHECK;
        return { ...READY_CHECK, outcome: "created" };
      }),
    );

    render(await OAuthAppsPage());

    expect(
      await screen.findByText(
        /can't sign in to this deployment as a Local PC yet/,
      ),
    ).toBeDefined();
    expect(within(card()).getByText("Not registered")).toBeDefined();

    await userEvent.click(within(card()).getByRole("button", REGISTER));

    expect(
      await screen.findByText(
        "Computers can sign in to this deployment as a Local PC.",
      ),
    ).toBeDefined();
    expect(posts).toEqual(["POST"]);
    expect(
      await screen.findByRole("listitem", { name: "AutoGPT Local PC" }),
    ).toBeDefined();
  });

  test("shows a skeleton while checking and an error card when the check fails", async () => {
    serve();
    server.use(
      http.get("/api/proxy/api/internal/oauth/admin/local-executor", () =>
        HttpResponse.json({ detail: "Database unavailable" }, { status: 500 }),
      ),
    );

    render(await OAuthAppsPage());

    expect(screen.getByTestId("local-executor-card-loading")).toBeDefined();
    expect(
      await screen.findByText(/retrieving the Local PC sign-in check/),
    ).toBeDefined();
  });
});
