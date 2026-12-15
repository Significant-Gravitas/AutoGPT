import { describe, expect, test, vi } from "vitest";
import userEvent from "@testing-library/user-event";

import {
  getDeleteV2DeleteOauthAppMockHandler204,
  getGetV2ListOauthAppsMockHandler200,
} from "@/app/api/__generated__/endpoints/admin/admin.msw";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import OAuthAppsPage from "../page";
import { listOf, makeApp, serve } from "./fixtures";

const { withRoleAccess } = vi.hoisted(() => {
  const authorize = vi.fn(async (component: unknown) => component);
  return { withRoleAccess: vi.fn(async () => authorize) };
});

vi.mock("@/lib/withRoleAccess", () => ({ withRoleAccess }));

describe("OAuth apps list", () => {
  test("shows each app with its details", async () => {
    serve({
      apps: [
        makeApp(),
        makeApp({
          id: "app-2",
          name: "Desktop helper",
          client_id: "desktop-helper",
          is_public: true,
          is_active: false,
          scopes: ["CONNECT_LOCAL_EXECUTOR"],
          owner_id: null,
          owner_email: null,
        }),
      ],
    });

    render(await OAuthAppsPage());

    const billing = await screen.findByRole("listitem", {
      name: "Billing portal",
    });
    expect(within(billing).getByText("billing-portal")).toBeDefined();
    expect(within(billing).getByText("Confidential")).toBeDefined();
    expect(within(billing).getByText("On")).toBeDefined();
    expect(within(billing).getByText("IDENTITY")).toBeDefined();
    expect(within(billing).getByText("READ_CREDITS")).toBeDefined();
    expect(
      within(billing).getByText(
        "Owner: admin@example.com · Registered 4 Mar 2026",
      ),
    ).toBeDefined();

    const desktop = screen.getByRole("listitem", { name: "Desktop helper" });
    expect(within(desktop).getByText("Public")).toBeDefined();
    expect(within(desktop).getByText("Off")).toBeDefined();
    expect(
      within(desktop).getByRole("button", { name: "Turn on Desktop helper" }),
    ).toBeDefined();
    expect(
      within(desktop).getByText(
        "Owner: none, the client registered itself · Registered 4 Mar 2026",
      ),
    ).toBeDefined();
  });

  test("says an app with no owner and a URL for a client ID is identified by its metadata document", async () => {
    serve({
      apps: [
        makeApp({
          id: "app-3",
          name: "Claude",
          client_id: "https://claude.ai/oauth/mcp-oauth-client-metadata",
          is_public: true,
          owner_id: null,
          owner_email: null,
        }),
      ],
    });

    render(await OAuthAppsPage());

    const claude = await screen.findByRole("listitem", { name: "Claude" });
    expect(
      within(claude).getByText(
        "Owner: none, the client is identified by its metadata document · Registered 4 Mar 2026",
      ),
    ).toBeDefined();
  });

  test("says when no app is registered", async () => {
    serve({ apps: [] });

    render(await OAuthAppsPage());

    expect(
      await screen.findByText("No OAuth apps are registered yet."),
    ).toBeDefined();
    expect(screen.queryByRole("list", { name: "OAuth apps" })).toBeNull();
  });

  test("searches the API for the typed text", async () => {
    serve();
    server.use(
      getGetV2ListOauthAppsMockHandler200(({ request }) => {
        const search = new URL(request.url).searchParams.get("search");
        if (search === null) return listOf([makeApp({ name: "Alpha" })]);
        if (search === "desk helper") {
          return listOf([makeApp({ id: "app-2", name: "Desktop helper" })]);
        }
        return listOf([]);
      }),
    );

    render(await OAuthAppsPage());
    await screen.findByRole("listitem", { name: "Alpha" });

    await userEvent.type(
      screen.getByRole("searchbox", { name: "Search apps" }),
      "desk helper",
    );

    expect(
      await screen.findByRole("listitem", { name: "Desktop helper" }),
    ).toBeDefined();
    await waitFor(() => {
      expect(screen.queryByRole("listitem", { name: "Alpha" })).toBeNull();
    });
  });

  test("shows a search as pending until its results are on screen", async () => {
    serve();
    let asked = false;
    let answer = () => {};
    const held = new Promise<void>((resolve) => {
      answer = resolve;
    });
    server.use(
      getGetV2ListOauthAppsMockHandler200(async ({ request }) => {
        const search = new URL(request.url).searchParams.get("search");
        if (search === null) return listOf([makeApp({ name: "Alpha" })]);
        if (search !== "desk") return listOf([]);
        asked = true;
        await held;
        return listOf([makeApp({ id: "app-2", name: "Desktop helper" })]);
      }),
    );

    try {
      render(await OAuthAppsPage());
      await screen.findByRole("listitem", { name: "Alpha" });
      expect(screen.queryByRole("status", { name: "Searching" })).toBeNull();

      await userEvent.type(
        screen.getByRole("searchbox", { name: "Search apps" }),
        "desk",
      );
      await waitFor(() => expect(asked).toBe(true));

      expect(screen.getByRole("status", { name: "Searching" })).toBeDefined();
    } finally {
      answer();
    }

    expect(
      await screen.findByRole("listitem", { name: "Desktop helper" }),
    ).toBeDefined();
    await waitFor(() => {
      expect(screen.queryByRole("status", { name: "Searching" })).toBeNull();
    });
  });

  test("names the search when nothing matches it", async () => {
    serve();
    server.use(
      getGetV2ListOauthAppsMockHandler200(({ request }) =>
        new URL(request.url).searchParams.get("search") === null
          ? listOf([makeApp({ name: "Alpha" })])
          : listOf([]),
      ),
    );

    render(await OAuthAppsPage());
    await screen.findByRole("listitem", { name: "Alpha" });

    await userEvent.type(
      screen.getByRole("searchbox", { name: "Search apps" }),
      "zzz",
    );

    expect(await screen.findByText("No apps match “zzz”.")).toBeDefined();
  });

  test("moves to the next page", async () => {
    serve();
    server.use(
      getGetV2ListOauthAppsMockHandler200(({ request }) =>
        new URL(request.url).searchParams.get("page") === "2"
          ? listOf([makeApp({ id: "app-2", name: "On page two" })], 2)
          : listOf([makeApp({ name: "On page one" })], 2),
      ),
    );

    render(await OAuthAppsPage());
    await screen.findByRole("listitem", { name: "On page one" });

    await userEvent.click(screen.getByRole("button", { name: "Next" }));

    expect(
      await screen.findByRole("listitem", { name: "On page two" }),
    ).toBeDefined();
    expect(screen.getByText("Page 2 of 2")).toBeDefined();
  });

  test("asks for the first page of a search typed on page two", async () => {
    const searches: { search: string; page: string | null }[] = [];
    serve();
    server.use(
      getGetV2ListOauthAppsMockHandler200(({ request }) => {
        const params = new URL(request.url).searchParams;
        const search = params.get("search");
        if (search === "desk") {
          searches.push({ search, page: params.get("page") });
          return listOf([makeApp({ id: "app-3", name: "Desktop helper" })]);
        }
        return params.get("page") === "2"
          ? listOf([makeApp({ id: "app-2", name: "On page two" })], 2)
          : listOf([makeApp({ name: "On page one" })], 2);
      }),
    );

    render(await OAuthAppsPage());
    await screen.findByRole("listitem", { name: "On page one" });
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    await screen.findByRole("listitem", { name: "On page two" });

    await userEvent.type(
      screen.getByRole("searchbox", { name: "Search apps" }),
      "desk",
    );

    expect(
      await screen.findByRole("listitem", { name: "Desktop helper" }),
    ).toBeDefined();
    expect(searches).toEqual([{ search: "desk", page: "1" }]);
  });

  test("goes back to the last page when the page it is on empties", async () => {
    let deleted = false;
    serve();
    server.use(
      getGetV2ListOauthAppsMockHandler200(({ request }) => {
        const onPageTwo = new URL(request.url).searchParams.get("page") === "2";
        const pageOne = [makeApp({ name: "On page one" })];
        if (deleted) return listOf(onPageTwo ? [] : pageOne, 1);
        return onPageTwo
          ? listOf([makeApp({ id: "app-2", name: "Last one" })], 2)
          : listOf(pageOne, 2);
      }),
      getDeleteV2DeleteOauthAppMockHandler204(() => {
        deleted = true;
        return undefined;
      }),
    );

    render(await OAuthAppsPage());
    await screen.findByRole("listitem", { name: "On page one" });
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    await userEvent.click(
      await screen.findByRole("button", { name: "Delete Last one" }),
    );
    const dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Delete app" }),
    );

    expect(
      await screen.findByRole("listitem", { name: "On page one" }),
    ).toBeDefined();
    expect(screen.queryByText("No OAuth apps are registered yet.")).toBeNull();
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: "Next" })).toBeNull();
    });
  });
});
