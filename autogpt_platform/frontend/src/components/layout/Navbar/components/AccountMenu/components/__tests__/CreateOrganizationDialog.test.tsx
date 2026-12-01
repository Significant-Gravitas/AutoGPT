import { resetClientRequestFailureLog } from "@/app/api/mutators/request-failure-log";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AccountMenu } from "../../AccountMenu";
import { AccountMenuOrgList } from "../AccountMenuOrgList";
import { slugifyOrgName } from "../CreateOrganizationDialog";

const PERSONAL_ORG: OrgResponse = {
  id: "org-personal",
  name: "Personal",
  slug: "personal",
  avatar_url: null,
  description: null,
  is_personal: true,
  member_count: 1,
  created_at: new Date("2025-01-01T00:00:00Z"),
};

const CREATED_ORG: OrgResponse = {
  id: "org-new",
  name: "Acme Robotics",
  slug: "acme-robotics",
  avatar_url: null,
  description: "Autonomous systems workspace",
  is_personal: false,
  member_count: 1,
  created_at: new Date("2026-01-01T00:00:00Z"),
};

function createTrackedJsonResponse(data: unknown) {
  let markConsumed!: () => void;
  const bodyConsumed = new Promise<void>((resolve) => {
    markConsumed = resolve;
  });
  let sent = false;
  const stream = new ReadableStream({
    pull(controller) {
      if (!sent) {
        sent = true;
        controller.enqueue(new TextEncoder().encode(JSON.stringify(data)));
      } else {
        controller.close();
        setTimeout(markConsumed, 0);
      }
    },
  });
  return {
    response: new Response(stream, {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }),
    bodyConsumed,
  };
}

describe("CreateOrganizationDialog", () => {
  beforeEach(() => {
    window.localStorage.clear();
    useOrgTeamStore.setState({
      activeOrgID: PERSONAL_ORG.id,
      activeTeamID: null,
      orgs: [PERSONAL_ORG],
      teams: [],
      isLoaded: true,
    });
  });

  afterEach(() => {
    resetClientRequestFailureLog();
  });

  it("derives valid slugs from organization names", () => {
    expect(slugifyOrgName("Acme Corp")).toBe("acme-corp");
    expect(slugifyOrgName("  Hello, World!! 2026  ")).toBe("hello-world-2026");
    expect(slugifyOrgName("---Team Alpha---")).toBe("team-alpha");
    expect(slugifyOrgName("!!!")).toBe("");
  });

  it("opens the Create organization dialog from AccountMenuOrgList and switches to the created org", async () => {
    const user = userEvent.setup();
    let capturedBody: Record<string, unknown> | null = null;

    server.use(
      http.post("*/api/orgs", async ({ request }) => {
        capturedBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json(CREATED_ORG);
      }),
      http.get("*/api/orgs", () => {
        return HttpResponse.json([PERSONAL_ORG, CREATED_ORG]);
      }),
    );

    render(<AccountMenuOrgList />);

    await user.click(
      screen.getByRole("button", { name: "Create organization" }),
    );

    const dialog = await screen.findByRole("dialog", {
      name: "Create organization",
    });
    const inDialog = within(dialog);

    const nameInput = inDialog.getByLabelText("Name");
    const slugInput = inDialog.getByLabelText("Slug");
    const descriptionInput = inDialog.getByLabelText("Description (optional)");

    await user.type(nameInput, "Acme Robotics");
    expect((slugInput as HTMLInputElement).value).toBe("acme-robotics");

    await user.type(descriptionInput, "Autonomous systems workspace");
    await user.click(
      inDialog.getByRole("button", { name: "Create organization" }),
    );

    await waitFor(() => {
      expect(
        screen.queryByRole("dialog", { name: "Create organization" }),
      ).toBeNull();
    });

    expect(capturedBody).toEqual({
      name: "Acme Robotics",
      slug: "acme-robotics",
      description: "Autonomous systems workspace",
    });
    expect(useOrgTeamStore.getState().activeOrgID).toBe(CREATED_ORG.id);
    expect(useOrgTeamStore.getState().orgs.map((o) => o.id)).toContain(
      CREATED_ORG.id,
    );
  });

  it("keeps the dialog open and usable when launched from the full AccountMenu nested popovers", async () => {
    const user = userEvent.setup();
    let capturedBody: Record<string, unknown> | null = null;

    server.use(
      http.post("*/api/orgs", async ({ request }) => {
        capturedBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json({
          ...CREATED_ORG,
          name: "Custom Org",
          slug: "custom-slug",
        });
      }),
      http.get("*/api/orgs", () => {
        return HttpResponse.json([
          PERSONAL_ORG,
          { ...CREATED_ORG, name: "Custom Org", slug: "custom-slug" },
        ]);
      }),
    );

    render(
      <AccountMenu
        userName="Ada Lovelace"
        userEmail="ada@example.com"
        menuItemGroups={[]}
      />,
    );

    await user.click(screen.getByTestId("profile-popout-menu-trigger"));
    await user.click(await screen.findByTestId("account-menu-org-trigger"));
    await user.click(
      await screen.findByRole("button", { name: "Create organization" }),
    );

    const dialog = await screen.findByRole("dialog", {
      name: "Create organization",
    });
    const inDialog = within(dialog);

    const nameInput = inDialog.getByLabelText("Name");
    const slugInput = inDialog.getByLabelText("Slug");

    await user.type(nameInput, "Custom Org");
    await user.clear(slugInput);
    await user.type(slugInput, "custom-slug");
    await user.click(
      inDialog.getByRole("button", { name: "Create organization" }),
    );

    await waitFor(() => {
      expect(useOrgTeamStore.getState().activeOrgID).toBe(CREATED_ORG.id);
    });

    expect(capturedBody).toEqual({
      name: "Custom Org",
      slug: "custom-slug",
    });
  });

  it("shows validation feedback for invalid slugs and keeps server errors visible without closing", async () => {
    const user = userEvent.setup();

    server.use(
      http.post("*/api/orgs", () => {
        return HttpResponse.json(
          { detail: "Slug 'acme-robotics' is already in use" },
          { status: 400 },
        );
      }),
    );

    render(<AccountMenuOrgList />);
    await user.click(
      screen.getByRole("button", { name: "Create organization" }),
    );

    const dialog = await screen.findByRole("dialog", {
      name: "Create organization",
    });
    const inDialog = within(dialog);

    const nameInput = inDialog.getByLabelText("Name");
    const slugInput = inDialog.getByLabelText("Slug");
    const submitButton = inDialog.getByRole("button", {
      name: "Create organization",
    });

    await user.type(nameInput, "Acme Robotics");
    await user.clear(slugInput);
    await user.type(slugInput, "Bad Slug!");

    expect(
      inDialog.getByText(
        "Start with a lowercase letter or number, then lowercase letters, numbers, or hyphens",
      ),
    ).toBeDefined();
    expect((submitButton as HTMLButtonElement).disabled).toBe(true);

    await user.clear(slugInput);
    await user.type(slugInput, "acme-robotics");
    expect((submitButton as HTMLButtonElement).disabled).toBe(false);

    await user.click(submitButton);

    const alert = await inDialog.findByRole("alert");
    expect(alert.textContent).toContain(
      "Slug 'acme-robotics' is already in use",
    );
    expect(
      screen.getByRole("dialog", { name: "Create organization" }),
    ).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
  });

  it("opens the Create organization dialog from AccountMenuOrgList when the user has no organizations yet", async () => {
    const user = userEvent.setup();
    useOrgTeamStore.setState({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      isLoaded: true,
    });

    render(<AccountMenuOrgList />);
    await user.click(
      screen.getByRole("button", { name: "Create organization" }),
    );

    expect(
      await screen.findByRole("dialog", { name: "Create organization" }),
    ).toBeDefined();
  });

  it("returns focus to the profile trigger when closing the dialog via Cancel or Escape", async () => {
    const user = userEvent.setup();

    render(
      <AccountMenu
        userName="Ada Lovelace"
        userEmail="ada@example.com"
        menuItemGroups={[]}
      />,
    );

    const profileTrigger = screen.getByTestId("profile-popout-menu-trigger");
    await user.click(profileTrigger);
    await user.click(await screen.findByTestId("account-menu-org-trigger"));
    await user.click(
      await screen.findByRole("button", { name: "Create organization" }),
    );

    const dialog = await screen.findByRole("dialog", {
      name: "Create organization",
    });
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }));

    await waitFor(() => {
      expect(
        screen.queryByRole("dialog", { name: "Create organization" }),
      ).toBeNull();
    });
    expect(document.activeElement).toBe(profileTrigger);

    await user.click(profileTrigger);
    await user.click(await screen.findByTestId("account-menu-org-trigger"));
    await user.click(
      await screen.findByRole("button", { name: "Create organization" }),
    );
    await screen.findByRole("dialog", { name: "Create organization" });
    await user.keyboard("{Escape}");

    await waitFor(() => {
      expect(
        screen.queryByRole("dialog", { name: "Create organization" }),
      ).toBeNull();
    });
    expect(document.activeElement).toBe(profileTrigger);
  });

  it("does not let a superseded org-list refresh drop a newly created organization", async () => {
    const user = userEvent.setup();
    const SECOND_ORG: OrgResponse = {
      ...CREATED_ORG,
      id: "org-second",
      name: "Beta Labs",
      slug: "beta-labs",
    };

    let resolveFirstGet: ((value: Response) => void) | undefined;
    let getCallCount = 0;

    try {
      server.use(
        http.post("*/api/orgs", async ({ request }) => {
          const body = (await request.json()) as {
            name: string;
            slug: string;
          };
          return HttpResponse.json(
            body.slug === CREATED_ORG.slug ? CREATED_ORG : SECOND_ORG,
          );
        }),
        http.get("*/api/orgs", () => {
          getCallCount += 1;
          if (getCallCount === 1) {
            return new Promise<Response>((resolve) => {
              resolveFirstGet = resolve;
            });
          }
          return HttpResponse.json([PERSONAL_ORG, CREATED_ORG, SECOND_ORG]);
        }),
      );

      render(<AccountMenuOrgList />);

      await user.click(
        screen.getByRole("button", { name: "Create organization" }),
      );
      let dialog = await screen.findByRole("dialog", {
        name: "Create organization",
      });
      await user.type(within(dialog).getByLabelText("Name"), "Acme Robotics");
      await user.click(
        within(dialog).getByRole("button", { name: "Create organization" }),
      );

      await waitFor(() => {
        expect(useOrgTeamStore.getState().activeOrgID).toBe(CREATED_ORG.id);
      });

      await user.click(
        screen.getByRole("button", { name: "Create organization" }),
      );
      dialog = await screen.findByRole("dialog", {
        name: "Create organization",
      });
      await user.type(within(dialog).getByLabelText("Name"), "Beta Labs");
      await user.click(
        within(dialog).getByRole("button", { name: "Create organization" }),
      );

      await waitFor(() => {
        expect(useOrgTeamStore.getState().activeOrgID).toBe(SECOND_ORG.id);
      });

      const { response: firstResponse, bodyConsumed: firstRefreshSettled } =
        createTrackedJsonResponse([PERSONAL_ORG, CREATED_ORG]);

      resolveFirstGet?.(firstResponse);
      resolveFirstGet = undefined;
      await firstRefreshSettled;

      expect(useOrgTeamStore.getState().orgs.map((o) => o.id)).toEqual([
        PERSONAL_ORG.id,
        CREATED_ORG.id,
        SECOND_ORG.id,
      ]);
      expect(useOrgTeamStore.getState().activeOrgID).toBe(SECOND_ORG.id);
    } finally {
      resolveFirstGet?.(HttpResponse.json([PERSONAL_ORG, CREATED_ORG]));
    }
  });

  it("shows slug required error when name produces an empty derived slug", async () => {
    const user = userEvent.setup();
    render(<AccountMenuOrgList />);

    await user.click(
      screen.getByRole("button", { name: "Create organization" }),
    );
    const dialog = await screen.findByRole("dialog", {
      name: "Create organization",
    });

    await user.type(within(dialog).getByLabelText("Name"), "!!!");

    expect(within(dialog).getByText("Slug is required")).toBeTruthy();
  });

  it("drops background org-list refresh after store context is cleared on logout", async () => {
    const user = userEvent.setup();
    let resolveGet: ((value: Response) => void) | undefined;

    try {
      server.use(
        http.post("*/api/orgs", () => HttpResponse.json(CREATED_ORG)),
        http.get(
          "*/api/orgs",
          () =>
            new Promise<Response>((resolve) => {
              resolveGet = resolve;
            }),
        ),
      );

      render(<AccountMenuOrgList />);

      await user.click(
        screen.getByRole("button", { name: "Create organization" }),
      );
      const dialog = await screen.findByRole("dialog", {
        name: "Create organization",
      });
      await user.type(within(dialog).getByLabelText("Name"), "Acme Robotics");
      await user.click(
        within(dialog).getByRole("button", { name: "Create organization" }),
      );

      await waitFor(() => {
        expect(useOrgTeamStore.getState().activeOrgID).toBe(CREATED_ORG.id);
      });

      useOrgTeamStore.getState().clearContext();

      const { response: refreshResponse, bodyConsumed: refreshSettled } =
        createTrackedJsonResponse([PERSONAL_ORG, CREATED_ORG]);

      resolveGet?.(refreshResponse);
      resolveGet = undefined;
      await refreshSettled;

      expect(useOrgTeamStore.getState().activeOrgID).toBeNull();
      expect(useOrgTeamStore.getState().orgs).toEqual([]);
    } finally {
      resolveGet?.(HttpResponse.json([PERSONAL_ORG, CREATED_ORG]));
    }
  });
});
