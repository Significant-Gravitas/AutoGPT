import { describe, expect, test, vi } from "vitest";
import userEvent from "@testing-library/user-event";

import {
  getDeleteV2DeleteOauthAppMockHandler204,
  getPatchV2UpdateOauthAppMockHandler200,
} from "@/app/api/__generated__/endpoints/admin/admin.msw";
import type { UpdateOAuthAppRequest } from "@/app/api/__generated__/models/updateOAuthAppRequest";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import OAuthAppsPage from "../page";
import { makeApp, serve } from "./fixtures";

const { withRoleAccess } = vi.hoisted(() => {
  const authorize = vi.fn(async (component: unknown) => component);
  return { withRoleAccess: vi.fn(async () => authorize) };
});

vi.mock("@/lib/withRoleAccess", () => ({ withRoleAccess }));

function recordPatches() {
  const patches: { url: string; body: UpdateOAuthAppRequest }[] = [];
  server.use(
    getPatchV2UpdateOauthAppMockHandler200(async ({ request }) => {
      const body = (await request.json()) as UpdateOAuthAppRequest;
      patches.push({ url: new URL(request.url).pathname, body });
      return makeApp(body as Partial<ReturnType<typeof makeApp>>);
    }),
  );
  return patches;
}

function recordDeletes() {
  const deletes: string[] = [];
  server.use(
    getDeleteV2DeleteOauthAppMockHandler204(({ request }) => {
      deletes.push(new URL(request.url).pathname);
      return undefined;
    }),
  );
  return deletes;
}

describe("OAuth app actions", () => {
  test("turns an app off only after it is confirmed", async () => {
    serve({ apps: [makeApp()] });
    const patches = recordPatches();

    render(await OAuthAppsPage());
    await userEvent.click(
      await screen.findByRole("button", { name: "Turn off Billing portal" }),
    );
    let dialog = await screen.findByRole("dialog");
    expect(
      within(dialog).getByText(/stops working within a minute/),
    ).toBeDefined();

    await userEvent.click(
      within(dialog).getByRole("button", { name: "Cancel" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(patches).toEqual([]);

    await userEvent.click(
      screen.getByRole("button", { name: "Turn off Billing portal" }),
    );
    dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Turn off" }),
    );

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(patches).toEqual([
      {
        url: "/api/proxy/api/internal/oauth/admin/apps/app-1",
        body: { is_active: false },
      },
    ]);
  });

  test("turns an app on", async () => {
    serve({ apps: [makeApp({ is_active: false })] });
    const patches = recordPatches();

    render(await OAuthAppsPage());
    await userEvent.click(
      await screen.findByRole("button", { name: "Turn on Billing portal" }),
    );

    await waitFor(() =>
      expect(patches).toEqual([
        {
          url: "/api/proxy/api/internal/oauth/admin/apps/app-1",
          body: { is_active: true },
        },
      ]),
    );
  });

  test("clears a description by sending null", async () => {
    serve({ apps: [makeApp()] });
    const patches = recordPatches();

    render(await OAuthAppsPage());
    await userEvent.click(
      await screen.findByRole("button", { name: "Edit Billing portal" }),
    );
    const dialog = await screen.findByRole("dialog");
    await userEvent.clear(within(dialog).getByLabelText(/^Description/));
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Save changes" }),
    );

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(patches).toEqual([
      {
        url: "/api/proxy/api/internal/oauth/admin/apps/app-1",
        body: { description: null },
      },
    ]);
  });

  test("sends only the fields that changed", async () => {
    serve({ apps: [makeApp()] });
    const patches = recordPatches();

    render(await OAuthAppsPage());
    await userEvent.click(
      await screen.findByRole("button", { name: "Edit Billing portal" }),
    );
    const dialog = await screen.findByRole("dialog");
    const name = within(dialog).getByLabelText("Name");
    await userEvent.clear(name);
    await userEvent.type(name, "Billing");
    await userEvent.click(
      within(dialog).getByRole("checkbox", { name: "Read Credits" }),
    );
    await userEvent.click(
      within(dialog).getByRole("checkbox", { name: "Read Run" }),
    );
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Save changes" }),
    );

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(patches).toEqual([
      {
        url: "/api/proxy/api/internal/oauth/admin/apps/app-1",
        body: { name: "Billing", scopes: ["IDENTITY", "READ_RUN"] },
      },
    ]);
  });

  test("deletes an app only after it is confirmed", async () => {
    serve({ apps: [makeApp()] });
    const deletes = recordDeletes();

    render(await OAuthAppsPage());
    await userEvent.click(
      await screen.findByRole("button", { name: "Delete Billing portal" }),
    );
    let dialog = await screen.findByRole("dialog");
    expect(
      within(dialog).getByText(
        /signed out, a connected computer within a minute.*can't be undone/s,
      ),
    ).toBeDefined();

    await userEvent.click(
      within(dialog).getByRole("button", { name: "Cancel" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(deletes).toEqual([]);

    await userEvent.click(
      screen.getByRole("button", { name: "Delete Billing portal" }),
    );
    dialog = await screen.findByRole("dialog");
    await userEvent.click(
      within(dialog).getByRole("button", { name: "Delete app" }),
    );

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(deletes).toEqual(["/api/proxy/api/internal/oauth/admin/apps/app-1"]);
  });
});
