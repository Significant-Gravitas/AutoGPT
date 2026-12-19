import { describe, expect, test, vi } from "vitest";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";

import { getPostV2RegisterOauthAppMockHandler201 } from "@/app/api/__generated__/endpoints/admin/admin.msw";
import type { CreateOAuthAppRequest } from "@/app/api/__generated__/models/createOAuthAppRequest";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";

import OAuthAppsPage from "../page";
import { makeApp, serve } from "./fixtures";

const { withRoleAccess } = vi.hoisted(() => {
  const authorize = vi.fn(async (component: unknown) => component);
  return { withRoleAccess: vi.fn(async () => authorize) };
});

vi.mock("@/lib/withRoleAccess", () => ({ withRoleAccess }));

const SECRET = "agpt_secret_example_value";

function acceptRegistration(bodies: CreateOAuthAppRequest[]) {
  server.use(
    getPostV2RegisterOauthAppMockHandler201(async ({ request }) => {
      const body = (await request.json()) as CreateOAuthAppRequest;
      bodies.push(body);
      return {
        ...makeApp({
          id: "app-new",
          name: body.name,
          client_id: body.client_id ?? "generated-id",
          is_public: body.is_public ?? false,
        }),
        client_secret: body.is_public ? null : SECRET,
      };
    }),
  );
}

async function openDialog(queryClient?: QueryClient) {
  render(await OAuthAppsPage(), { queryClient });
  await screen.findByText("No OAuth apps are registered yet.");
  await userEvent.click(screen.getByRole("button", { name: "Register app" }));
  return screen.findByRole("dialog");
}

async function fillForm(dialog: HTMLElement) {
  await userEvent.type(
    within(dialog).getByLabelText("Name"),
    "  Billing portal ",
  );
  await userEvent.type(
    within(dialog).getByLabelText("Redirect URIs, one per line"),
    "https://billing.example.com/callback{Enter}{Enter}http://localhost:8080/cb",
  );
  await userEvent.click(
    within(dialog).getByRole("checkbox", { name: "Identity" }),
  );
}

function submitButton(dialog: HTMLElement) {
  return within(dialog).getByRole("button", { name: "Register app" });
}

describe("Register an OAuth app", () => {
  test("ties the scopes error to the scopes group", async () => {
    serve();
    const dialog = await openDialog();
    const identity = within(dialog).getByRole("checkbox", { name: "Identity" });

    await userEvent.click(identity);
    await userEvent.click(identity);

    const message = await within(dialog).findByText(
      "Choose at least one scope",
    );
    const scopes = within(dialog).getByRole("group", { name: "Scopes" });
    expect(scopes.getAttribute("aria-describedby")?.split(" ")).toContain(
      message.id,
    );
  });

  test("shows no API key note above the scopes", async () => {
    serve();
    const dialog = await openDialog();

    within(dialog).getByRole("group", { name: "Scopes" });
    expect(within(dialog).queryByText(/never adds access/)).toBeNull();
  });

  test("registers a confidential app and shows its secret once", async () => {
    serve();
    const bodies: CreateOAuthAppRequest[] = [];
    acceptRegistration(bodies);
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    const dialog = await openDialog(queryClient);
    await fillForm(dialog);
    await waitFor(() =>
      expect(submitButton(dialog)).toHaveProperty("disabled", false),
    );
    await userEvent.click(submitButton(dialog));

    expect(await within(dialog).findByText(SECRET)).toBeDefined();
    expect(within(dialog).getByText(/won't be shown again/)).toBeDefined();
    expect(bodies).toEqual([
      {
        name: "Billing portal",
        redirect_uris: [
          "https://billing.example.com/callback",
          "http://localhost:8080/cb",
        ],
        scopes: ["IDENTITY"],
        is_public: false,
      },
    ]);

    await userEvent.keyboard("{Escape}");
    const stillOpen = screen.getByRole("dialog");
    expect(within(stillOpen).getByText(SECRET)).toBeDefined();
    expect(
      within(stillOpen).queryByRole("button", { name: "Close" }),
    ).toBeNull();

    await userEvent.click(within(dialog).getByRole("button", { name: "Done" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await waitFor(() =>
      expect(
        JSON.stringify(
          queryClient
            .getMutationCache()
            .getAll()
            .map((mutation) => mutation.state.data),
        ),
      ).not.toContain(SECRET),
    );
    await userEvent.click(screen.getByRole("button", { name: "Register app" }));
    const reopened = await screen.findByRole("dialog");
    expect(within(reopened).queryByText(SECRET)).toBeNull();
    expect(within(reopened).getByLabelText("Name")).toHaveProperty("value", "");
  });

  test("registers a public app with its chosen client ID and no secret", async () => {
    serve();
    const bodies: CreateOAuthAppRequest[] = [];
    acceptRegistration(bodies);

    const dialog = await openDialog();
    await fillForm(dialog);
    await userEvent.click(
      within(dialog).getByRole("radio", { name: /^Public/ }),
    );
    await userEvent.type(
      within(dialog).getByLabelText("Client ID (optional)"),
      "desktop.app",
    );
    await waitFor(() =>
      expect(submitButton(dialog)).toHaveProperty("disabled", false),
    );
    await userEvent.click(submitButton(dialog));

    expect(
      await within(dialog).findByText(/public client, so it has no secret/),
    ).toBeDefined();
    expect(within(dialog).getByText("desktop.app")).toBeDefined();
    expect(within(dialog).queryByText("Client secret")).toBeNull();
    expect(bodies).toEqual([
      expect.objectContaining({ is_public: true, client_id: "desktop.app" }),
    ]);
  });

  test("puts a taken client ID's refusal on the client ID field and keeps the form", async () => {
    serve();
    server.use(
      http.post("/api/proxy/api/internal/oauth/admin/apps", () =>
        HttpResponse.json(
          { detail: "The client ID 'taken-id' is already taken." },
          { status: 409 },
        ),
      ),
    );

    const dialog = await openDialog();
    await fillForm(dialog);
    const clientID = within(dialog).getByLabelText("Client ID (optional)");
    await userEvent.type(clientID, "taken-id");
    await waitFor(() =>
      expect(submitButton(dialog)).toHaveProperty("disabled", false),
    );
    await userEvent.click(submitButton(dialog));

    const message = await within(dialog).findByText(
      "The client ID 'taken-id' is already taken.",
    );
    expect(clientID.getAttribute("aria-describedby")).toContain(message.id);
    expect(screen.getByRole("dialog")).toBe(dialog);
    expect(clientID).toHaveProperty("value", "taken-id");
    expect(within(dialog).getByLabelText("Name")).toHaveProperty(
      "value",
      "  Billing portal ",
    );
  });

  test("shows the server's refusals against the form", async () => {
    serve();
    server.use(
      http.post("/api/proxy/api/internal/oauth/admin/apps", () =>
        HttpResponse.json(
          {
            message: "Invalid request",
            detail: [
              {
                loc: ["body", "redirect_uris"],
                msg: "Value error, each redirect URI must use HTTPS",
                type: "value_error",
              },
              { loc: ["body"], msg: "Something else is wrong", type: "x" },
            ],
            hint: "Check the fields",
          },
          { status: 422 },
        ),
      ),
    );

    const dialog = await openDialog();
    await fillForm(dialog);
    await waitFor(() =>
      expect(submitButton(dialog)).toHaveProperty("disabled", false),
    );
    await userEvent.click(submitButton(dialog));

    expect(
      await within(dialog).findByText("Each redirect URI must use HTTPS"),
    ).toBeDefined();
    expect(within(dialog).getByRole("alert")).toHaveProperty(
      "textContent",
      "Something else is wrong",
    );
  });

  test("keeps what is typed into the redirect URI field", async () => {
    serve();

    const dialog = await openDialog();
    const field = within(dialog).getByLabelText(
      "Redirect URIs, one per line",
    ) as HTMLTextAreaElement;

    await expectTypingKept(field, "https://a.example.com/cb");
    await expectTypingKept(field, "http://127.0.0.1:9/cb ", 0);
  });
});
