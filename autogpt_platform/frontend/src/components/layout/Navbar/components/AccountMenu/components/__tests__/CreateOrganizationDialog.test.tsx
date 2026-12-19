import { resetClientRequestFailureLog } from "@/app/api/mutators/request-failure-log";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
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

async function openCreateOrgFromAccountMenu(
  user: ReturnType<typeof userEvent.setup>,
) {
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
  return screen.findByRole("dialog", { name: "Create organization" });
}

describe("CreateOrganizationDialog", () => {
  beforeEach(() => {
    window.localStorage.clear();
    server.use(
      http.get("*/api/feature-flags", () =>
        HttpResponse.json({
          flags: { [Flag.SHOW_ORG_SETTINGS]: true },
          configured: true,
        }),
      ),
    );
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
    expect(slugifyOrgName("Société Générale")).toBe("societe-generale");
    expect(slugifyOrgName("Müller & Söhne")).toBe("muller-sohne");
    expect(slugifyOrgName(`${"a".repeat(99)} beta`)).toBe("a".repeat(99));
    expect(slugifyOrgName("!!!")).toBe("");
  });

  it("creates an organization from AccountMenu and switches to it", async () => {
    const user = userEvent.setup();
    let capturedBody: Record<string, unknown> | null = null;

    server.use(
      http.post("*/api/orgs", async ({ request }) => {
        capturedBody = (await request.json()) as Record<string, unknown>;
        return HttpResponse.json(CREATED_ORG);
      }),
    );

    const dialog = await openCreateOrgFromAccountMenu(user);
    const inDialog = within(dialog);

    const nameInput = inDialog.getByLabelText("Name");
    const slugInput = inDialog.getByLabelText("Slug");
    const descriptionInput = inDialog.getByLabelText("Description (optional)");

    expect(slugInput.getAttribute("spellcheck")).toBe("false");
    expect(slugInput.getAttribute("autocomplete")).toBe("off");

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

  it("allows editing the derived slug when launched from the full AccountMenu nested popovers", async () => {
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
    );

    const dialog = await openCreateOrgFromAccountMenu(user);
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

    const dialog = await openCreateOrgFromAccountMenu(user);
    const inDialog = within(dialog);

    const nameInput = inDialog.getByLabelText("Name");
    const slugInput = inDialog.getByLabelText("Slug");
    const submitButton = inDialog.getByRole("button", {
      name: "Create organization",
    });

    await user.type(nameInput, "Acme Robotics");
    await user.clear(slugInput);
    await user.type(slugInput, "Bad Slug!");

    const slugErrorText = inDialog.getByText(
      "Start with a lowercase letter or number, then lowercase letters, numbers, or hyphens",
    );
    expect(slugErrorText).toBeDefined();
    expect(slugInput.getAttribute("aria-invalid")).toBe("true");
    expect(slugInput.getAttribute("aria-describedby")).toBe(slugErrorText.id);
    expect(slugErrorText.closest('[data-slot="input-field"]')).toBeNull();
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

  it("opens the Create organization dialog from AccountMenu when the user has no organizations yet", async () => {
    const user = userEvent.setup();
    useOrgTeamStore.setState({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      isLoaded: true,
    });

    const dialog = await openCreateOrgFromAccountMenu(user);
    expect(dialog).toBeDefined();
  });

  it("returns focus to the profile trigger when closing the dialog via Cancel or Escape", async () => {
    const user = userEvent.setup();

    const dialog = await openCreateOrgFromAccountMenu(user);
    const profileTrigger = screen.getByTestId("profile-popout-menu-trigger");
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

  it("shows slug required error when name produces an empty derived slug", async () => {
    const user = userEvent.setup();
    const dialog = await openCreateOrgFromAccountMenu(user);

    await user.type(within(dialog).getByLabelText("Name"), "!!!");

    expect(within(dialog).getByText("Slug is required")).toBeTruthy();
  });
});
