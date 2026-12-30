import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
  ADMIN_BILLING_MEMBER,
  ADMIN_MEMBER,
  BILLING_MEMBER,
  PLAIN_MEMBER,
  TEAM_ORG,
  membersViewedAs,
  mockOrg,
  seedActiveOrg,
} from "./fixtures";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

async function open(name: string) {
  await userEvent.click(
    await screen.findByRole("button", { name: new RegExp(`^${name}`) }),
  );
  return within(await screen.findByRole("dialog"));
}

async function openLeave(name: string) {
  const panel = await open(name);
  await userEvent.click(panel.getByRole("button", { name: /^Leave Acme Inc/ }));
  return within(
    await screen.findByRole("dialog", { name: "Leaving Acme Inc" }),
  );
}

type Panel = Awaited<ReturnType<typeof open>>;

const lines = (panel: Panel) =>
  panel.getAllByRole("listitem").map((line) => line.textContent);

function mailOf(link: HTMLElement) {
  const [address, query] = (link.getAttribute("href") ?? "").split("?");
  const parts = new URLSearchParams(query.replaceAll("+", "%2B"));
  return {
    to: address.replace("mailto:", ""),
    subject: parts.get("subject"),
    body: parts.get("body")?.replaceAll("\r\n", "\n"),
  };
}

beforeEach(() => {
  window.localStorage.clear();
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  seedActiveOrg(TEAM_ORG);
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("Leaving", () => {
  it("tells a member who can remove them, what is deleted, and writes to the owner", async () => {
    mockOrg({
      members: membersViewedAs(PLAIN_MEMBER, [
        ADMIN_MEMBER,
        ADMIN_BILLING_MEMBER,
      ]),
    });
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob");
    expect(
      panel.getByText(
        "You can't leave by yourself yet. See who can remove you, and what is deleted.",
      ),
    ).toBeDefined();
    await userEvent.click(
      panel.getByRole("button", { name: /^Leave Acme Inc/ }),
    );
    const dialog = within(
      await screen.findByRole("dialog", { name: "Leaving Acme Inc" }),
    );

    expect(
      dialog.getByText(
        "You can't leave by yourself yet. Olivia or an admin (Abby or Adam) can remove you. When that happens:",
      ),
    ).toBeDefined();
    expect(lines(dialog)).toEqual([
      "Your chats, files and experts in Acme IncWith what Otto remembers of you there.Deleted",
      "Your runs, schedules, triggers and templatesDeleted",
      "Your own connections and API keys in Acme IncAnything built on the keys stops working.Deleted",
      "Workflows only you can openTheir Marketplace listings go too.Deleted",
      "Workflows other people useThey go to the owner or a teammateStay at Acme Inc",
      "Your personal account, and everything in itStay yours",
    ]);
    expect(
      dialog.getByText(
        "The button opens an email to Olivia. Nothing is removed until Olivia does it.",
      ),
    ).toBeDefined();
    expect(
      mailOf(dialog.getByRole("link", { name: "Ask Olivia to remove you" })),
    ).toEqual({
      to: "jane@acme.test",
      subject: "Please remove me from Acme Inc",
      body: "Hi Olivia, please remove me from Acme Inc on AutoGPT. I know my chats, files, runs and experts there will be deleted.\n\nThanks, Bob",
    });

    await userEvent.click(
      dialog.getByRole("button", { name: "Stay at Acme Inc" }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("leaves a long name out of the button and the mark", async () => {
    const org = { ...TEAM_ORG, name: "Northwind Trading Company" };
    seedActiveOrg(org);
    mockOrg({ org, members: membersViewedAs(PLAIN_MEMBER) });
    render(<OrganizationSettingsPage />);
    const panel = await open("Bob");
    await userEvent.click(
      panel.getByRole("button", { name: /^Leave Northwind/ }),
    );
    const dialog = within(
      await screen.findByRole("dialog", {
        name: "Leaving Northwind Trading Company",
      }),
    );
    expect(dialog.getByRole("button", { name: "Stay" })).toBeDefined();
    expect(lines(dialog)).toContain(
      "Workflows other people useThey go to the owner or a teammateStay there",
    );
  });

  it.each([
    [[], "Olivia can remove you."],
    [
      ["1", "2", "3", "4"].map((id) => ({ ...ADMIN_MEMBER, user_id: id })),
      "Olivia or an admin can remove you.",
    ],
  ])("doesn't list no admins, or many", async (admins, sentence) => {
    mockOrg({ members: membersViewedAs(PLAIN_MEMBER, admins) });
    render(<OrganizationSettingsPage />);
    const dialog = await openLeave("Bob");
    expect(
      dialog.getByText(
        `You can't leave by yourself yet. ${sentence} When that happens:`,
      ),
    ).toBeDefined();
  });

  it.each([
    ["Adam", ADMIN_MEMBER, true],
    ["Billy", BILLING_MEMBER, false],
  ])(
    "sends %s, who has a role, to the owner",
    async (name, viewer, canInvite) => {
      mockOrg({ members: membersViewedAs(viewer) });
      render(<OrganizationSettingsPage />);
      const panel = await open(name);
      expect(
        panel.getByText("Only Olivia can remove you, because you have a role."),
      ).toBeDefined();
      await userEvent.click(
        panel.getByRole("button", { name: /^Leave Acme Inc/ }),
      );
      const dialog = within(
        await screen.findByRole("dialog", { name: "Leaving Acme Inc" }),
      );
      expect(
        dialog.getByText(
          "You can't leave by yourself yet. Only Olivia can remove you, because you have a role. When that happens:",
        ),
      ).toBeDefined();
      expect(
        lines(dialog).includes(
          "Any invitations you sent that nobody has acceptedTaken backDeleted",
        ),
      ).toBe(canInvite);
    },
  );
});
