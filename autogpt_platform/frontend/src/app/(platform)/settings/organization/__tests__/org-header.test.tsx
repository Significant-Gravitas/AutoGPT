import { getPatchV2UpdateOrganizationMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { UpdateOrgRequest } from "@/app/api/__generated__/models/updateOrgRequest";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
  ADMIN_BILLING_MEMBER,
  ADMIN_MEMBER,
  BILLING_MEMBER,
  OWNER_MEMBER,
  PLAIN_MEMBER,
  TEAM_ORG,
  membersViewedAs,
  mockOrg,
  mockOrgDetails,
  seedActiveOrg,
} from "./fixtures";

const mockSearchParams = vi.hoisted(() => ({
  current: new URLSearchParams(),
}));
const toastSpy = vi.hoisted(() => vi.fn());

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useSearchParams: () => mockSearchParams.current,
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/settings/organization",
  useParams: () => ({}),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return {
    ...actual,
    toast: (...args: Parameters<typeof actual.toast>) => toastSpy(...args),
  };
});

const NOTE = "Otto and your experts read this in every chat here.";
const AVATAR_URL = "*/api/orgs/:orgId/avatar";

// The page as this person sees it, over a server that keeps what it is sent.
function openAs(
  viewer: OrgMemberResponse,
  changes: Partial<OrgResponse> = {},
  members = membersViewedAs(viewer),
) {
  let org = { ...TEAM_ORG, ...changes };
  const saved: UpdateOrgRequest[] = [];
  mockOrg({ members });
  mockOrgDetails(() => org);
  server.use(
    getPatchV2UpdateOrganizationMockHandler(async ({ request }) => {
      const body = (await request.json()) as UpdateOrgRequest;
      saved.push(body);
      org = {
        ...org,
        name: body.name ?? org.name,
        description:
          body.description == null ? org.description : body.description || null,
      };
      return org;
    }),
    http.post(AVATAR_URL, () => {
      org = { ...org, avatar_url: `/api/orgs/${org.id}/avatar/new.png` };
      return HttpResponse.json(org);
    }),
  );
  render(<OrganizationSettingsPage />);
  return saved;
}

const findHeader = async () => within(await screen.findByTestId("org-header"));

async function openEdit() {
  await userEvent.click(
    (await findHeader()).getByRole("button", { name: "Edit" }),
  );
  return within(await screen.findByRole("dialog", { name: "Edit Acme Inc" }));
}

type EditDialog = Awaited<ReturnType<typeof openEdit>>;

const nameField = (dialog: EditDialog) =>
  dialog.getByRole<HTMLInputElement>("textbox", { name: "Name" });
const aboutField = (dialog: EditDialog) =>
  dialog.getByRole<HTMLTextAreaElement>("textbox", { name: "About Acme Inc" });
const saveButton = (dialog: EditDialog) =>
  dialog.getByRole<HTMLButtonElement>("button", { name: "Save changes" });

async function chooseLogo(dialog: EditDialog, file: File) {
  fireEvent.change(dialog.getByLabelText("Logo"), {
    target: { files: [file] },
  });
}

const picture = (name = "logo.png", type = "image/png") =>
  new File(["picture"], name, { type });

beforeEach(() => {
  toastSpy.mockClear();
  window.localStorage.clear();
  window.history.replaceState(null, "", "/");
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  mockSearchParams.current = new URLSearchParams();
  seedActiveOrg(TEAM_ORG);
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("The organization's head", () => {
  it.each([
    ["the owner", OWNER_MEMBER, "You own Acme Inc."],
    ["an admin", ADMIN_MEMBER, "You're an admin of Acme Inc. Olivia owns it."],
    [
      "an admin and billing manager",
      ADMIN_BILLING_MEMBER,
      "You're an admin and billing manager of Acme Inc. Olivia owns it.",
    ],
    [
      "a billing manager",
      BILLING_MEMBER,
      "You're a billing manager of Acme Inc. Olivia owns it.",
    ],
    ["a member", PLAIN_MEMBER, "You're a member of Acme Inc. Olivia owns it."],
  ])("tells %s who they are here", async (_, viewer, sentence) => {
    openAs(
      viewer,
      {},
      viewer === OWNER_MEMBER
        ? [OWNER_MEMBER, PLAIN_MEMBER]
        : membersViewedAs(viewer),
    );
    const header = await findHeader();
    expect(header.getByText(sentence)).toBeDefined();
    expect(header.queryAllByRole("button", { name: "Edit" })).toHaveLength(
      viewer.is_admin ? 1 : 0,
    );
  });

  it("says no more of an owner without a name", async () => {
    const [owner, ...others] = membersViewedAs(PLAIN_MEMBER);
    openAs(PLAIN_MEMBER, {}, [{ ...owner, name: null }, ...others]);
    expect(
      (await findHeader()).getByText("You're a member of Acme Inc."),
    ).toBeDefined();
  });

  it("tells an owner that nobody else is in it", async () => {
    openAs(OWNER_MEMBER, {}, [OWNER_MEMBER]);
    expect(
      (await findHeader()).getByText(
        "You own Acme Inc, and you're the only person in it.",
      ),
    ).toBeDefined();
  });

  it("shows the logo", async () => {
    openAs(PLAIN_MEMBER, { avatar_url: "/api/orgs/org-company/avatar/a.png" });
    await findHeader();
    expect(
      screen
        .getByTestId("org-header")
        .querySelector("img")
        ?.getAttribute("src"),
    ).toBe("/api/proxy/api/orgs/org-company/avatar/a.png");
  });
});

describe("What a company says about itself", () => {
  it.each([
    ["a member", PLAIN_MEMBER],
    ["a billing manager", BILLING_MEMBER],
    ["an admin", ADMIN_MEMBER],
  ])("stands in the head for %s", async (_, viewer) => {
    openAs(viewer);
    const about = await screen.findByRole("region", { name: "About Acme Inc" });
    expect(about.textContent).toBe("We make everything");
  });

  it("shows a long one whole on request", async () => {
    const height = vi
      .spyOn(HTMLElement.prototype, "scrollHeight", "get")
      .mockReturnValue(120);
    try {
      openAs(PLAIN_MEMBER, { description: "We make everything.\nIn Leeds." });
      const about = within(
        await screen.findByRole("region", { name: "About Acme Inc" }),
      );
      const more = await about.findByRole("button", { name: "Show more" });
      expect(more.getAttribute("aria-expanded")).toBe("false");

      await userEvent.click(more);
      const less = about.getByRole("button", { name: "Show less" });
      expect(less.getAttribute("aria-expanded")).toBe("true");
      expect(document.activeElement).toBe(less);

      await userEvent.click(less);
      expect(about.getByRole("button", { name: "Show more" })).toBeDefined();
    } finally {
      height.mockRestore();
    }
  });

  it("is left out for a member while nothing is written", async () => {
    openAs(PLAIN_MEMBER, { description: null });
    await findHeader();
    expect(screen.queryByText(/About|few lines/)).toBeNull();
  });

  it.each([
    ["the owner", OWNER_MEMBER],
    ["an admin", ADMIN_MEMBER],
  ])("can be added by %s while nothing is written", async (_, viewer) => {
    const saved = openAs(viewer, { description: null });
    await userEvent.click(
      (await findHeader()).getByRole("button", {
        name: "Add a few lines about Acme Inc",
      }),
    );
    const dialog = within(await screen.findByRole("dialog"));
    await expectTypingKept(aboutField(dialog), "We bake 日本語 bread.");
    await userEvent.click(saveButton(dialog));

    expect(
      await screen.findByRole("region", { name: "About Acme Inc" }),
    ).toBeDefined();
    expect(saved).toEqual([{ description: "We bake 日本語 bread." }]);
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Organization updated" }),
    );
  });
});

describe("Edit", () => {
  it("renames the organization, here and in the list of organizations", async () => {
    const saved = openAs(OWNER_MEMBER);
    const dialog = await openEdit();
    const name = nameField(dialog);
    expect(name.value).toBe("Acme Inc");
    expect(
      dialog.getByText(
        "Shown in the organization menu, on Home and in invitations.",
      ),
    ).toBeDefined();
    expect(saveButton(dialog).disabled).toBe(true);

    await expectTypingKept(name, " Studio", name.value.length);
    await userEvent.click(saveButton(dialog));

    expect(
      await screen.findByRole("heading", { level: 1, name: "Acme Inc Studio" }),
    ).toBeDefined();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(saved).toEqual([{ name: "Acme Inc Studio" }]);
    expect(useOrgTeamStore.getState().orgs[0].name).toBe("Acme Inc Studio");
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Name saved" }),
    );
  });

  it("changes and clears what the company says about itself", async () => {
    const saved = openAs(ADMIN_MEMBER);
    let dialog = await openEdit();
    const box = aboutField(dialog);
    expect(dialog.getByRole("textbox", { description: NOTE })).toBe(box);
    expect(dialog.getByText("18 / 2,000")).toBeDefined();
    await expectTypingKept(box, "In Leeds, ", 0);
    await userEvent.click(saveButton(dialog));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    dialog = await openEdit();
    await userEvent.clear(aboutField(dialog));
    await userEvent.click(saveButton(dialog));
    await waitFor(() =>
      expect(saved).toEqual([
        { description: "In Leeds, We make everything" },
        { description: "" },
      ]),
    );
  });

  it.each(["x", "🍞"])(
    "takes 2,000 of %s, and not one more",
    async (letter) => {
      const saved = openAs(OWNER_MEMBER);
      const dialog = await openEdit();
      const box = aboutField(dialog);

      fireEvent.change(box, { target: { value: letter.repeat(2001) } });
      expect(
        await dialog.findByText("Must be 2,000 characters or less"),
      ).toBeDefined();
      expect(saveButton(dialog).disabled).toBe(true);

      fireEvent.change(box, { target: { value: letter.repeat(2000) } });
      await waitFor(() => expect(saveButton(dialog).disabled).toBe(false));
      await userEvent.click(saveButton(dialog));
      await waitFor(() =>
        expect(saved).toEqual([{ description: letter.repeat(2000) }]),
      );
    },
  );

  it("says what is wrong with a name", async () => {
    openAs(OWNER_MEMBER);
    const dialog = await openEdit();
    await userEvent.clear(nameField(dialog));
    const problem = await dialog.findByText("Enter a name.");
    expect(nameField(dialog).getAttribute("aria-describedby")).toBe(problem.id);
    fireEvent.change(nameField(dialog), {
      target: { value: "x".repeat(101) },
    });
    expect(
      await dialog.findByText("Keep the name under 100 letters."),
    ).toBeDefined();
    expect(saveButton(dialog).disabled).toBe(true);
  });

  it("keeps what was typed when it can't be saved, to try again", async () => {
    openAs(OWNER_MEMBER);
    let isDown = true;
    server.use(
      http.patch("*/api/orgs/:orgId", () =>
        isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : HttpResponse.json({ ...TEAM_ORG, name: "Acme Studio" }),
      ),
    );
    const dialog = await openEdit();
    await userEvent.clear(nameField(dialog));
    await userEvent.type(nameField(dialog), "Acme Studio");
    await userEvent.click(saveButton(dialog));

    expect((await dialog.findByRole("alert")).textContent).toBe(
      "We couldn't save that.",
    );
    expect(nameField(dialog).value).toBe("Acme Studio");

    isDown = false;
    await userEvent.click(dialog.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("shows the server's reason when it refuses what was typed", async () => {
    openAs(OWNER_MEMBER);
    server.use(
      http.patch("*/api/orgs/:orgId", () =>
        HttpResponse.json(
          {
            detail: [
              {
                type: "value_error",
                loc: ["body", "description"],
                msg: "Value error, Must be 2,000 characters or less",
              },
            ],
          },
          { status: 422 },
        ),
      ),
    );
    const dialog = await openEdit();
    await userEvent.type(nameField(dialog), " Studio");
    await userEvent.click(saveButton(dialog));

    expect((await dialog.findByRole("alert")).textContent).toBe(
      "Must be 2,000 characters or less",
    );
  });

  it("stays open while it saves", async () => {
    openAs(OWNER_MEMBER);
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      http.patch("*/api/orgs/:orgId", async () => {
        await held;
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      }),
    );
    const dialog = await openEdit();
    await userEvent.type(nameField(dialog), " Studio");
    try {
      await userEvent.click(saveButton(dialog));
      await waitFor(() =>
        expect(nameField(dialog).closest("fieldset")?.disabled).toBe(true),
      );
      await userEvent.keyboard("{Escape}");
      expect(
        screen.getByRole("dialog", { name: "Edit Acme Inc" }),
      ).toBeDefined();
    } finally {
      answer();
    }
    await dialog.findByRole("alert");
    expect(nameField(dialog).value).toBe("Acme Inc Studio");
  });

  it("asks before it throws changes away", async () => {
    const saved = openAs(OWNER_MEMBER);
    let dialog = await openEdit();
    await userEvent.type(nameField(dialog), " Studio");
    await userEvent.click(dialog.getByRole("button", { name: "Cancel" }));

    const question = within(
      await screen.findByRole("dialog", { name: "Discard your changes?" }),
    );
    await userEvent.click(
      question.getByRole("button", { name: "Keep editing" }),
    );
    dialog = within(
      await screen.findByRole("dialog", { name: "Edit Acme Inc" }),
    );
    expect(nameField(dialog).value).toBe("Acme Inc Studio");

    await userEvent.keyboard("{Escape}");
    await userEvent.click(
      await screen.findByRole("button", { name: "Discard" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    dialog = await openEdit();
    expect(nameField(dialog).value).toBe("Acme Inc");
    await userEvent.click(dialog.getByText("Close", { ignore: ".sr-only" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(saved).toEqual([]);
  });

  it("opens from its own address, and leaves it when it closes", async () => {
    mockSearchParams.current = new URLSearchParams({ edit: "1" });
    window.history.replaceState(null, "", "/settings/organization?edit=1");
    openAs(ADMIN_MEMBER);
    const dialog = within(
      await screen.findByRole("dialog", { name: "Edit Acme Inc" }),
    );
    await userEvent.click(dialog.getByText("Close", { ignore: ".sr-only" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(window.location.search).toBe("");
  });

  it("stays closed on that address for somebody who can't edit", async () => {
    mockSearchParams.current = new URLSearchParams({ edit: "1" });
    openAs(BILLING_MEMBER);
    await findHeader();
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("The logo", () => {
  it("is saved at once, and leaves the rest of Edit as it is", async () => {
    openAs(OWNER_MEMBER);
    const dialog = await openEdit();
    await userEvent.type(nameField(dialog), " Studio");
    expect(dialog.getByRole("button", { name: "Upload a logo" })).toBeDefined();
    await chooseLogo(dialog, picture());

    expect(
      await dialog.findByRole("button", { name: "Replace" }),
    ).toBeDefined();
    expect(toastSpy).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Logo saved" }),
    );
    expect(nameField(dialog).value).toBe("Acme Inc Studio");
    expect(dialog.getByRole("button", { name: "Cancel" })).toBeDefined();
    expect(useOrgTeamStore.getState().orgs[0].avatarUrl).toBe(
      "/api/proxy/api/orgs/org-company/avatar/new.png",
    );
  });

  it.each([
    [picture("logo.svg", "image/svg+xml"), "Use a PNG, JPG, GIF or WebP."],
    [picture("logo.jfif", "image/jpeg"), "Use a PNG, JPG, GIF or WebP."],
    [
      new File([new Uint8Array(5 * 1024 * 1024 + 1)], "logo.png", {
        type: "image/png",
      }),
      "That picture is over 5 MB.",
    ],
  ])("isn't sent when the server wouldn't take it", async (file, problem) => {
    openAs(OWNER_MEMBER);
    let sent = 0;
    server.use(
      http.post(AVATAR_URL, () => {
        sent += 1;
        return HttpResponse.json(TEAM_ORG);
      }),
    );
    const dialog = await openEdit();
    await chooseLogo(dialog, file);
    expect((await dialog.findByRole("alert")).textContent).toBe(problem);
    expect(sent).toBe(0);
  });

  it("says so when it can't be saved", async () => {
    openAs(OWNER_MEMBER);
    server.use(
      http.post(AVATAR_URL, () =>
        HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    const dialog = await openEdit();
    await chooseLogo(dialog, picture());
    expect((await dialog.findByRole("alert")).textContent).toBe(
      "We couldn't save that.",
    );
  });

  it("says so too once Edit has been closed", async () => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    openAs(OWNER_MEMBER);
    server.use(
      http.post(AVATAR_URL, async () => {
        await held;
        return HttpResponse.json({ detail: "Down" }, { status: 500 });
      }),
    );
    try {
      const dialog = await openEdit();
      await chooseLogo(dialog, picture());
      await userEvent.keyboard("{Escape}");
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    } finally {
      answer();
    }
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "We couldn't save Acme Inc's logo.",
          variant: "destructive",
        }),
      ),
    );
  });

  it("stays when a name saved before it is answered after it", async () => {
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    openAs(OWNER_MEMBER);
    server.use(
      http.patch("*/api/orgs/:orgId", async () => {
        await held;
        return HttpResponse.json({
          ...TEAM_ORG,
          name: "Acme Inc Studio",
          avatar_url: null,
        });
      }),
    );
    const avatarUrl = () => useOrgTeamStore.getState().orgs[0].avatarUrl;
    try {
      const dialog = await openEdit();
      await userEvent.type(nameField(dialog), " Studio");
      await userEvent.click(saveButton(dialog));
      await chooseLogo(dialog, picture());
      await waitFor(() => expect(avatarUrl()).toContain("new.png"));
    } finally {
      answer();
    }
    await waitFor(() =>
      expect(useOrgTeamStore.getState().orgs[0].name).toBe("Acme Inc Studio"),
    );
    expect(avatarUrl()).toContain("new.png");
  });
});
