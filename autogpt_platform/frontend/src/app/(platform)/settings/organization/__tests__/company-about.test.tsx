import { getPatchV2UpdateOrganizationMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { UpdateOrgRequest } from "@/app/api/__generated__/models/updateOrgRequest";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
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

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

const NOTE = "Otto and your experts read this in every chat here.";
const LABEL = `About ${TEAM_ORG.name}`;

function openAs(viewer: OrgMemberResponse, about = TEAM_ORG.description) {
  let org = { ...TEAM_ORG, description: about };
  const saved: UpdateOrgRequest[] = [];
  mockOrg({ members: membersViewedAs(viewer) });
  mockOrgDetails(() => org);
  server.use(
    getPatchV2UpdateOrganizationMockHandler(async ({ request }) => {
      const body = (await request.json()) as UpdateOrgRequest;
      saved.push(body);
      org = { ...org, description: body.description?.trim() || null };
      return org;
    }),
  );
  render(<OrganizationSettingsPage />);
  return saved;
}

function findBox() {
  return screen.findByRole<HTMLTextAreaElement>("textbox", { name: LABEL });
}

async function save() {
  await userEvent.click(screen.getByRole("button", { name: "Save changes" }));
}

describe("What a company says about itself", () => {
  beforeEach(() => {
    window.localStorage.clear();
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    seedActiveOrg(TEAM_ORG);
  });

  afterEach(() => {
    delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  });

  it.each([
    ["the owner", OWNER_MEMBER],
    ["an admin", ADMIN_MEMBER],
  ])("lets %s change it, and says who reads it", async (_, viewer) => {
    const saved = openAs(viewer);

    const box = await findBox();
    expect(box.value).toBe("We make everything");
    expect(screen.getByRole("textbox", { description: NOTE })).toBe(box);
    expect(screen.getByText("18 / 2,000")).toBeDefined();

    await expectTypingKept(box, " and 日本語", box.value.length);
    await expectTypingKept(box, "In Leeds, ", 0);
    expect(screen.getByText("36 / 2,000")).toBeDefined();
    await save();

    await waitFor(() =>
      expect(saved).toEqual([
        { description: "In Leeds, We make everything and 日本語" },
      ]),
    );
  });

  it.each(["x", "🍞"])("saves 2,000 of %s", async (character) => {
    const saved = openAs(OWNER_MEMBER);
    const longest = character.repeat(2000);

    fireEvent.change(await findBox(), { target: { value: longest } });
    expect(screen.getByText("2,000 / 2,000")).toBeDefined();
    await save();

    await waitFor(() => expect(saved).toEqual([{ description: longest }]));
  });

  it("says so when a text is longer than that, and keeps it", async () => {
    const saved = openAs(OWNER_MEMBER);
    const box = await findBox();

    fireEvent.change(box, { target: { value: "x".repeat(2001) } });
    await save();

    expect(
      await screen.findByText("Must be 2,000 characters or less"),
    ).toBeDefined();
    expect(box.value).toHaveLength(2001);
    expect(saved).toEqual([]);
  });

  it("clears it when the box is emptied", async () => {
    const saved = openAs(OWNER_MEMBER);

    await userEvent.clear(await findBox());
    await save();

    await waitFor(() => expect(saved).toEqual([{ description: "" }]));
    expect((await findBox()).value).toBe("");
    expect(screen.getByText("0 / 2,000")).toBeDefined();
  });

  it("keeps what is typed while a save is on its way", async () => {
    openAs(OWNER_MEMBER);
    let answer = () => {};
    const answered = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      getPatchV2UpdateOrganizationMockHandler(async () => {
        await answered;
        return { ...TEAM_ORG, description: "We bake." };
      }),
    );
    const box = await findBox();
    try {
      await userEvent.clear(box);
      await userEvent.type(box, "We bake.");
      await save();

      await userEvent.type(box, " Bread.");
    } finally {
      answer();
    }

    // Saved without the last word, which is there to be saved next.
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Save changes" }),
      ).toHaveProperty("disabled", false),
    );
    expect(box.value).toBe("We bake. Bread.");
    await expectTypingKept(box, " Cakes.");
  });

  it.each([
    ["a member", PLAIN_MEMBER],
    ["a billing manager", BILLING_MEMBER],
  ])("shows %s all of it, with nothing to write in", async (_, viewer) => {
    openAs(viewer, "We make everything.\nFor everyone.");

    const shown = await screen.findByRole("region", { name: LABEL });
    expect(shown.textContent).toContain("We make everything.\nFor everyone.");
    expect(shown.textContent).toContain(NOTE);
    expect(screen.queryByRole("textbox", { name: LABEL })).toBeNull();
    expect(screen.queryByRole("button", { name: "Save changes" })).toBeNull();
  });

  it("tells a member when nothing is written yet", async () => {
    openAs(PLAIN_MEMBER, null);

    expect(
      await screen.findByText(
        "Nothing here yet. An owner or admin can write it.",
      ),
    ).toBeDefined();
  });
});
