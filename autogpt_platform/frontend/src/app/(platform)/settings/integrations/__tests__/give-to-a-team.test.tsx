import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV2ListChatConnectionsMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetV1ListCredentialsMockHandler,
  getGetV1ListProvidersMockHandler,
} from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { servePlanStopped } from "@/app/(platform)/teams/[teamId]/__tests__/experts";
import {
  GRACE,
  LEE,
  NADIA,
  serveTeam,
  signInAs,
  signOut,
  teamMember,
} from "@/app/(platform)/teams/[teamId]/__tests__/place";
import {
  DESIGN,
  GENERAL,
  OPS,
} from "@/app/(platform)/teams/__tests__/fixtures";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import SettingsIntegrationsPage from "../page";

const toastSpy = vi.hoisted(() => vi.fn(() => ({ dismiss: vi.fn() })));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast: toastSpy,
}));

function own(
  id: string,
  provider: string,
  fields: Partial<CredentialsMetaResponse> = {},
): CredentialsMetaResponse {
  return {
    id,
    provider,
    service: provider,
    type: "api_key",
    title: null,
    scopes: null,
    username: null,
    host: null,
    is_managed: false,
    ...fields,
  };
}

const GOOGLE = own("google-1", "google", {
  type: "oauth2",
  title: NADIA.email,
  username: NADIA.email,
});
const BILLING = own("google-2", "google", {
  type: "oauth2",
  title: "billing@acme.test",
  username: "billing@acme.test",
});
const GITHUB = own("github-1", "github", { title: "acme-release-bot" });
const CHATGPT = own("codex-1", "codex", {
  type: "oauth2",
  title: "My ChatGPT",
  service: "openai",
});

const MINE: TeamResponse = { ...DESIGN, is_team_admin: true, member_count: 3 };
const LEES: TeamResponse = { ...OPS, is_member: true };

/** Takes what is given; answers with `status` until told otherwise. */
function openPage(
  answer: () => Response | null = () => null,
  { google = GOOGLE, teams = [GENERAL, MINE, LEES] } = {},
) {
  serveTeam({ team: MINE });
  const sent: unknown[] = [];
  server.use(
    getGetV1ListCredentialsMockHandler([google, BILLING, GITHUB, CHATGPT]),
    getGetV1ListProvidersMockHandler([]),
    getGetV2ListChatConnectionsMockHandler200(),
    http.get("*/api/integrations/:provider/credentials", () =>
      HttpResponse.json([]),
    ),
    getGetV2ListWorkspacesMockHandler(teams),
    http.get("*/api/orgs/:orgId/workspaces/:teamId/members", ({ params }) =>
      HttpResponse.json(
        params.teamId === MINE.id
          ? [
              teamMember(NADIA, { is_admin: true }),
              teamMember(GRACE),
              teamMember(LEE),
            ]
          : [teamMember(LEE, { is_admin: true }), teamMember(NADIA)],
      ),
    ),
    http.post(
      "*/api/integrations/credentials/:id/give",
      async ({ params, request }) => {
        sent.push([params.id, await request.json()]);
        return (
          answer() ??
          HttpResponse.json({
            given: true,
            credential: {
              ...[GOOGLE, BILLING, GITHUB].find(({ id }) => id === params.id),
              owner_type: "TEAM",
              team_id: MINE.id,
            },
          })
        );
      },
    ),
  );
  render(<SettingsIntegrationsPage />);
  return sent;
}

async function openGive(title: string) {
  await userEvent.click(
    await screen.findByRole("button", { name: `More for ${title}` }),
  );
  await userEvent.click(
    await screen.findByRole("menuitem", { name: "Give to a team…" }),
  );
  return within(
    await screen.findByRole("dialog", { name: `Give ${title} to a team?` }),
  );
}

const lines = (dialog: Pick<typeof screen, "getAllByRole">) =>
  dialog.getAllByRole("listitem").map((line) => line.textContent);

describe("Giving one's own connection to a team", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  it("asks which team, says what it means, and gives it for good", async () => {
    const sent = openPage();
    const dialog = await openGive(NADIA.email);
    expect(
      dialog.getByRole("button", { name: "Give it to a team" }),
    ).toHaveProperty("disabled", true);

    const lees = await dialog.findByRole("radio", { name: /^Ops/ });
    expect(lees.getAttribute("aria-disabled")).toBe("true");
    await waitFor(() =>
      expect(lees.textContent).toContain("Lee Chen connects for Ops."),
    );
    await userEvent.click(dialog.getByRole("radio", { name: /^Design/ }));

    expect(
      await dialog.findByText("Grace and Lee will act as you at Google"),
    ).toBeDefined();
    expect(lines(dialog)).toEqual([
      "Grace and Lee will act as you at GoogleIn Design's workflows and in their own runs. So will anyone who joins Design.",
      "They can read and send your mail, and change your calendarIn your Drive they can open and edit the files picked or made here.",
      "It moves to Design and leaves your listWorkflows that already use it keep working. Yours too, while you're in Design.",
      "You can't take it backDesign can only remove it, which signs it out at Google for everyone.",
    ]);
    expect(dialog.getByText(/like design@acme\.test/)).toBeDefined();
    expect(sent).toEqual([]);

    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: `${NADIA.email} is Design's`,
          description: "Choose which of Design's experts use it.",
        }),
      ),
    );
    expect(sent).toEqual([
      [GOOGLE.id, { team_id: MINE.id, confirm_sign_in: true }],
    ]);
  });

  it("names the account where it isn't the person's own address", async () => {
    openPage();
    const dialog = await openGive("billing@acme.test");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    expect(
      await dialog.findByText(
        "Grace and Lee will act as billing@acme.test at Google",
      ),
    ).toBeDefined();
    expect(
      dialog.getByText(
        "They can read and send its mail, and change its calendar",
      ),
    ).toBeDefined();
  });

  it("says less about a key", async () => {
    openPage();
    const dialog = await openGive("acme-release-bot");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    expect(lines(dialog)).toEqual([
      "All 3 members of Design can use it, and the experts you chooseNobody can read the key.",
      "It moves to Design and leaves your listWorkflows that already use it keep working. Yours too, while you're in Design.",
      "You can't take it backDesign can only remove it.",
    ]);
    expect(dialog.queryByText(/Rather not hand over/)).toBeNull();
  });

  it("stays the person's while a trigger uses it", async () => {
    openPage(() => HttpResponse.json({ detail: "Triggers" }, { status: 409 }));
    const dialog = await openGive("acme-release-bot");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    expect((await dialog.findByRole("alert")).textContent).toBe(
      "A trigger uses it. Remove the trigger first.",
    );
    expect(toastSpy).not.toHaveBeenCalled();
    expect(dialog.getByRole("button", { name: "Keep it mine" })).toBeDefined();
  });

  async function giveReleaseBot() {
    const dialog = await openGive("acme-release-bot");
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    return dialog;
  }

  it.each([
    [
      "says that it failed when it is still on their list",
      502,
      () => HttpResponse.json([GITHUB]),
      "Couldn't give acme-release-bot to Design. It is still yours. Please try again.",
    ],
    [
      "doesn't know when their list can't be read",
      502,
      () => HttpResponse.json({ detail: "Down" }, { status: 400 }),
      "We couldn't check whether Design got acme-release-bot. Load this page again to see whose it is.",
    ],
    [
      "doesn't know when it was gone before",
      404,
      () => HttpResponse.json([]),
      "We couldn't check whether Design got acme-release-bot. Load this page again to see whose it is.",
    ],
    [
      "says that they lost the role",
      403,
      () => HttpResponse.json([GITHUB]),
      "You're no longer a team admin of Design. It is still yours.",
    ],
  ])("%s", async (_, status, list, words) => {
    openPage(() => {
      server.use(http.get("*/api/integrations/credentials", list));
      return HttpResponse.json({ detail: "No" }, { status });
    });
    const dialog = await giveReleaseBot();
    expect((await dialog.findByRole("alert")).textContent).toBe(words);
    expect(toastSpy).not.toHaveBeenCalled();
  });

  it("is given when only the answer got lost", async () => {
    openPage(() => {
      server.use(
        http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
      );
      return HttpResponse.json({ detail: "Bad gateway" }, { status: 502 });
    });
    await giveReleaseBot();
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({ title: "acme-release-bot is Design's" }),
      ),
    );
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("says that there is no team to somebody who is only in General", async () => {
    openPage(undefined, { teams: [GENERAL] });
    const dialog = await openGive("acme-release-bot");
    expect(
      await dialog.findByText(
        "You're only in General, so there is no team to give it to.",
      ),
    ).toBeDefined();
  });

  it("says why in the server's words when there is no plan for it", async () => {
    const why = "Acme's plan ended on Dec 20. Ask Nadia to renew it.";
    openPage(() => HttpResponse.json({ detail: why }, { status: 402 }));
    const dialog = await giveReleaseBot();
    expect((await dialog.findByRole("alert")).textContent).toBe(why);
  });

  it("has no second try when it can't be told whose it is", async () => {
    openPage(() => {
      server.use(
        http.get("*/api/integrations/credentials", () =>
          HttpResponse.json({ detail: "Down" }, { status: 400 }),
        ),
      );
      return HttpResponse.json({ detail: "Bad gateway" }, { status: 502 });
    });
    const dialog = await giveReleaseBot();
    await dialog.findByRole("alert");
    for (const name of ["Give it to Design", "Change"])
      expect(dialog.getByRole("button", { name })).toHaveProperty(
        "disabled",
        true,
      );
    const closing = dialog
      .getAllByRole("button", { name: "Close" })
      .find((button) => button.textContent === "Close")!;
    await userEvent.click(closing);
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("still gives once the plan has stopped, and offers no sign-in", async () => {
    servePlanStopped("none");
    const sent = openPage();
    const dialog = await openGive(NADIA.email);
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    await waitFor(() =>
      expect(dialog.queryByText(/Rather not hand over/)).toBeNull(),
    );
    expect(dialog.queryByText(/plan/)).toBeNull();
    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    await waitFor(() => expect(sent).toHaveLength(1));
  });

  it("says only what a Google account allows", async () => {
    const scopes = ["https://www.googleapis.com/auth/gmail.readonly"];
    openPage(undefined, { google: { ...GOOGLE, scopes } });
    const dialog = await openGive(NADIA.email);
    expect(
      dialog.getByText("Google · signs in as you · without Drive and Calendar"),
    ).toBeDefined();
    await userEvent.click(
      await dialog.findByRole("radio", { name: /^Design/ }),
    );
    expect(await dialog.findByText("They can read your mail")).toBeDefined();
  });

  it("isn't offered for a sign-in that stays with its account", async () => {
    openPage();
    await userEvent.click(
      await screen.findByRole("button", { name: "More for My ChatGPT" }),
    );
    const give = await screen.findByRole("menuitem", {
      name: "Give to a team…",
    });
    expect(give.getAttribute("aria-disabled")).toBe("true");
    expect(
      screen.getByText("Stays with the account that made it."),
    ).toBeDefined();
    expect(screen.getByRole("menuitem", { name: "Remove" })).toBeDefined();
  });
});
