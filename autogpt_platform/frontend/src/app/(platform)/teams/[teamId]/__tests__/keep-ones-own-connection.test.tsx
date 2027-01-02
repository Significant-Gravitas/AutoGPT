import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { openOAuthPopup } from "@/lib/oauth-popup";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { DESIGN, GENERAL } from "../../__tests__/fixtures";
import { STRIPE, renderExpertsTab, serveTeamExperts } from "./experts";
import { NADIA, serveTeam, signInAs, signOut } from "./place";

const toastSpy = vi.hoisted(() => vi.fn(() => ({ dismiss: vi.fn() })));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  toast: toastSpy,
}));

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ teamId: "team-design" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/teams/team-design",
  useSearchParams: () => new URLSearchParams(),
}));

const signedIn = vi.hoisted(() => ({
  now: Promise.resolve({ code: "a-code", state: "a-state" }),
}));

// The service's own window, answered as if the person went through it.
vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: vi.fn(() => null),
  openOAuthPopup: vi.fn(() => ({
    promise: signedIn.now,
    cleanup: { abort: vi.fn() },
    popupBlocked: false,
    fallbackBlocked: false,
  })),
}));

const account = (id: string, provider: string, username: string) => ({
  id,
  provider,
  service: provider,
  type: "oauth2",
  title: username,
  username,
  scopes: [],
});

type Account = ReturnType<typeof account>;

const OUTLOOK = account("mine", "microsoft", "nadia@acme.test");
const GOOGLE = account("mine", "google", "nadia@acme.test");

/** The person's own list, and a sign-in that leaves `after` in it and gives
 *  `made` back. The server says that it is new when its id is. */
function serveSignIn(before: Account[], made: Account, after: Account[]) {
  let own = before;
  const answer = {
    ...made,
    made_new: before.every(({ id }) => id !== made.id),
  };
  const given: unknown[] = [];
  server.use(
    http.get("*/api/integrations/credentials", () => HttpResponse.json(own)),
    http.get("*/api/integrations/:provider/credentials", ({ params }) =>
      HttpResponse.json(
        own.filter(({ provider }) => provider === params.provider),
      ),
    ),
    http.get("*/api/integrations/:provider/login", () =>
      HttpResponse.json({
        login_url: "https://service.test/login",
        state_token: "a-state",
      }),
    ),
    http.post("*/api/integrations/:provider/callback", () => {
      own = after;
      return HttpResponse.json(answer);
    }),
    http.post("*/api/mcp/oauth/login", () =>
      HttpResponse.json({
        login_url: "https://service.test/login",
        state_token: "a-state",
      }),
    ),
    http.post("*/api/mcp/oauth/callback", () => {
      own = after;
      return HttpResponse.json(answer);
    }),
    http.post("*/api/integrations/credentials/:id/give", ({ params }) => {
      given.push(params.id);
      own = own.filter(({ id }) => id !== params.id);
      return HttpResponse.json({ given: true, credential: STRIPE });
    }),
  );
  return { given, ownIDs: () => own.map(({ id }) => id) };
}

async function openService(
  name: string,
  label: RegExp,
  teamName = DESIGN.name,
) {
  const team = { ...DESIGN, name: teamName, is_team_admin: true };
  serveTeam({ team });
  serveTeamExperts({ connections: [STRIPE] });
  server.use(
    getGetV1ListProvidersMockHandler([
      {
        name,
        service: name,
        description: "",
        supported_auth_types: ["oauth2" as const],
      },
    ]),
    getGetV2ListWorkspacesMockHandler([GENERAL, team]),
  );
  renderExpertsTab();
  await userEvent.click(
    await screen.findByRole("button", { name: /^Connect for / }),
  );
  const dialog = within(await screen.findByRole("dialog"));
  await userEvent.click(await dialog.findByRole("button", { name: label }));
  return dialog;
}

interface Said {
  title: string;
  description: string;
  action?: ReactElement;
}

const lastSaid = () =>
  (toastSpy.mock.calls as unknown as [Said][]).slice(-1)[0][0];

const said = () =>
  (toastSpy.mock.calls as unknown as [{ title: string }][]).map(
    ([{ title }]) => title,
  );

describe("Connecting for a team with a sign-in", () => {
  beforeEach(() => {
    signedIn.now = Promise.resolve({ code: "a-code", state: "a-state" });
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  it("gives the team an account that wasn't connected before, and says so once", async () => {
    const other = account("made-here", "google", "design@acme.test");
    const { given, ownIDs } = serveSignIn([GOOGLE], other, [GOOGLE, other]);
    const dialog = await openService("google", /^Google/);
    await userEvent.click(
      await dialog.findByRole("button", { name: "Sign in for Design" }),
    );
    await waitFor(() =>
      expect(said()).toEqual([
        "Design has Google, signed in as design@acme.test",
      ]),
    );
    expect(given).toEqual(["made-here"]);
    expect(ownIDs()).toEqual(["mine"]);
  });

  it("offers no Microsoft account the person has, and keeps it theirs when they sign in with it", async () => {
    const { given, ownIDs } = serveSignIn([OUTLOOK], OUTLOOK, [OUTLOOK]);
    const dialog = await openService("microsoft", /^Microsoft/);
    const signIn = await dialog.findByRole("button", {
      name: "Sign in with Microsoft",
    });
    expect(dialog.queryByText("nadia@acme.test")).toBeNull();
    expect(dialog.queryByRole("button", { name: "Done" })).toBeNull();
    await userEvent.click(signIn);
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Design didn't get nadia@acme.test",
          description:
            "You already had it connected as your own, so it stays yours. Sign in with another account for Design, or give this one.",
          duration: Infinity,
        }),
      ),
    );
    expect(said()).toHaveLength(1);
    expect(given).toEqual([]);
    expect(ownIDs()).toEqual(["mine"]);
  });

  async function signInWithTheirOwn() {
    const served = serveSignIn([GOOGLE], GOOGLE, [GOOGLE]);
    const dialog = await openService("google", /^Google/);
    await userEvent.click(
      await dialog.findByRole("button", { name: "Sign in for Design" }),
    );
    await waitFor(() =>
      expect(said()).toEqual(["Design didn't get nadia@acme.test"]),
    );
    return served;
  }

  async function pressGiveThisOne() {
    render(lastSaid().action!);
    await userEvent.click(
      screen.getByRole("button", { name: "Give this one…" }),
    );
    return within(
      await screen.findByRole("dialog", {
        name: "Give nadia@acme.test to Design?",
      }),
    );
  }

  it("gives the one they had once they say so, and not before", async () => {
    const { given, ownIDs } = await signInWithTheirOwn();
    const dialog = await pressGiveThisOne();
    expect(dialog.getByText(/ will act as you at Google$/)).toBeDefined();
    expect(given).toEqual([]);
    await userEvent.click(
      dialog.getByRole("button", { name: "Give it to Design" }),
    );
    await waitFor(() =>
      expect(said().slice(1)).toEqual(["nadia@acme.test is Design's"]),
    );
    expect(given).toEqual(["mine"]);
    expect(ownIDs()).toEqual([]);
  });

  it("opens the same service again for somebody who would rather sign in", async () => {
    await signInWithTheirOwn();
    const dialog = await pressGiveThisOne();
    await userEvent.click(
      dialog.getByRole("link", {
        name: "Sign in with an account made for the team",
      }),
    );
    const connect = within(
      await screen.findByRole("dialog", { name: "Connect a service" }),
    );
    expect(
      await connect.findByRole("button", { name: "Sign in for Design" }),
    ).toBeDefined();
    expect(connect.getByText("For Design")).toBeDefined();
  });

  it("does so too while that dialog is open on its list", async () => {
    await signInWithTheirOwn();
    await userEvent.click(
      await screen.findByRole("button", { name: /^Connect for / }),
    );
    const connect = within(
      await screen.findByRole("dialog", { name: "Connect a service" }),
    );
    expect(await connect.findByLabelText("Search services")).toBeDefined();
    // The message lies over the dialog, and may be pressed there.
    render(lastSaid().action!);
    fireEvent.click(
      screen.getByRole("button", { name: "Give this one…", hidden: true }),
    );
    const give = within(
      await screen.findByRole("dialog", {
        name: "Give nadia@acme.test to Design?",
      }),
    );
    fireEvent.click(
      give.getByRole("link", {
        name: "Sign in with an account made for the team",
      }),
    );
    expect(
      await screen.findByRole("button", { name: "Sign in for Design" }),
    ).toBeDefined();
  });

  it("keeps the message without its button once the page is left", async () => {
    await signInWithTheirOwn();
    expect(lastSaid().action).toBeDefined();
    cleanup();
    expect(said()).toHaveLength(2);
    expect(lastSaid()).toMatchObject({
      title: "Design didn't get nadia@acme.test",
      description:
        "You already had it connected as your own, so it stays yours. Sign in with another account for Design.",
    });
    expect(lastSaid().action).toBeUndefined();
  });

  it("leaves the new connection with the person when an MCP sign-in took the old one's place", async () => {
    const old = {
      ...account("mine", "mcp", ""),
      title: "MCP: tools.test",
      service_name: "Tools",
    };
    const instead = { ...old, id: "made-here" };
    const { given, ownIDs } = serveSignIn([old], instead, [instead]);
    const dialog = await openService("mcp", /^MCP/i);
    await userEvent.type(
      await dialog.findByLabelText("Server URL"),
      "https://tools.test/mcp",
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Sign in for Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Design didn't get Tools",
          description:
            "You already had this account connected as your own, so it stays yours. Sign in with another account for Design, or give this one.",
        }),
      ),
    );
    expect(given).toEqual([]);
    expect(ownIDs()).toEqual(["made-here"]);
  });

  it("leaves a long team name out", async () => {
    const { given } = serveSignIn([GOOGLE], GOOGLE, [GOOGLE]);
    const dialog = await openService(
      "google",
      /^Google/,
      "International Partnerships and Alliances",
    );
    await userEvent.click(
      await dialog.findByRole("button", { name: "Sign in for this team" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "The team didn't get nadia@acme.test",
          description:
            "You already had it connected as your own, so it stays yours. Sign in with another account for the team, or give this one.",
        }),
      ),
    );
    expect(given).toEqual([]);
  });

  it("keeps whom it is for as it is while the sign-in runs", async () => {
    let finish = () => {};
    signedIn.now = new Promise((resolve) => {
      finish = () => resolve({ code: "a-code", state: "a-state" });
    });
    const other = account("made-here", "google", "design@acme.test");
    const { given } = serveSignIn([], other, [other]);
    const dialog = await openService("google", /^Google/);
    await userEvent.click(
      await dialog.findByRole("button", { name: "Change" }),
    );
    await userEvent.click(
      dialog.getByRole("button", { name: "Sign in for Design" }),
    );
    const justYou = dialog.getByRole("radio", { name: /^Just you/ });
    try {
      await waitFor(() =>
        expect(justYou.getAttribute("aria-disabled")).toBe("true"),
      );
      await userEvent.click(justYou);
      expect(
        dialog
          .getByRole("radio", { name: /^Design/ })
          .getAttribute("aria-checked"),
      ).toBe("true");
    } finally {
      finish();
    }
    await waitFor(() => expect(given).toEqual(["made-here"]));
  });

  it.each([
    [
      "is on nobody's list but the team's",
      true,
      { title: "Design has Google, signed in as design@acme.test" },
    ],
    [
      "can't be looked up",
      false,
      {
        title: "We don't know whether Design got design@acme.test",
        duration: Infinity,
      },
    ],
  ])(
    "doesn't call it theirs when the answer got lost and it %s",
    async (_, canRead, said) => {
      const other = account("made-here", "google", "design@acme.test");
      const { ownIDs } = serveSignIn([GOOGLE], other, [GOOGLE, other]);
      let isGiven = false;
      server.use(
        http.post("*/api/integrations/credentials/:id/give", () => {
          isGiven = true;
          return HttpResponse.json({ detail: "Bad gateway" }, { status: 502 });
        }),
        http.get("*/api/integrations/credentials", () => {
          if (!isGiven)
            return HttpResponse.json(
              ownIDs().length > 1 ? [GOOGLE, other] : [GOOGLE],
            );
          return canRead
            ? HttpResponse.json([GOOGLE])
            : HttpResponse.json({ detail: "Down" }, { status: 400 });
        }),
      );
      const dialog = await openService("google", /^Google/);
      server.use(
        http.get("*/api/integrations/shared-credentials", () =>
          HttpResponse.json(
            isGiven && canRead
              ? [STRIPE, { ...other, owner_type: "TEAM", team_id: DESIGN.id }]
              : [STRIPE],
          ),
        ),
      );
      await userEvent.click(
        await dialog.findByRole("button", { name: "Sign in for Design" }),
      );
      await waitFor(() =>
        expect(toastSpy).toHaveBeenCalledWith(expect.objectContaining(said)),
      );
      expect(toastSpy).toHaveBeenCalledTimes(1);
      if (canRead)
        expect(
          await screen.findByRole("listitem", { name: "Google" }),
        ).toBeDefined();
    },
  );

  // The person comes back from the service while their own list isn't there yet.
  async function comeBackBeforeTheList() {
    const other = account("made-here", "google", "design@acme.test");
    const { given } = serveSignIn([], other, [other]);
    let list = () => {};
    const listed = new Promise<void>((resolve) => {
      list = resolve;
    });
    let isMade = false;
    server.use(
      http.get("*/api/integrations/credentials", async () => {
        await listed;
        return HttpResponse.json(isMade ? [other] : []);
      }),
      http.post("*/api/integrations/:provider/callback", () => {
        isMade = true;
        return HttpResponse.json({ ...other, made_new: true });
      }),
    );
    const popup = vi.mocked(openOAuthPopup);
    popup.mockClear();
    const dialog = await openService("google", /^Google/);
    await userEvent.click(
      await dialog.findByRole("button", { name: "Sign in for Design" }),
    );
    await waitFor(() => expect(popup).toHaveBeenCalled());
    await signedIn.now;
    await aMoment();
    return { given, list: () => list(), isMade: () => isMade };
  }

  const aMoment = () => new Promise((resolve) => setTimeout(resolve, 200));

  it("waits for what the person had before the sign-in is made a connection", async () => {
    const { given, list, isMade } = await comeBackBeforeTheList();
    try {
      expect(isMade()).toBe(false);
    } finally {
      list();
    }
    await waitFor(() => expect(given).toEqual(["made-here"]));
  });

  it("makes nothing of a sign-in once the dialog was closed", async () => {
    const { given, list, isMade } = await comeBackBeforeTheList();
    try {
      await userEvent.keyboard("{Escape}");
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    } finally {
      list();
    }
    await aMoment();
    expect(isMade()).toBe(false);
    expect(given).toEqual([]);
  });

  it.each([
    [
      "says that it isn't new",
      { made_new: false },
      "Design didn't get design@acme.test",
    ],
    [
      "doesn't say whether it is new",
      {},
      "Connected, but it is still only yours",
    ],
  ])(
    "gives nothing that isn't on their list from before when the server %s",
    async (_, says, title) => {
      // As after connecting the same account in another tab meanwhile.
      const other = account("made-elsewhere", "google", "design@acme.test");
      const { given } = serveSignIn([], other, [other]);
      let isSignedIn = false;
      server.use(
        http.get("*/api/integrations/credentials", () =>
          HttpResponse.json(isSignedIn ? [other] : []),
        ),
        http.post("*/api/integrations/:provider/callback", () => {
          isSignedIn = true;
          return HttpResponse.json({ ...other, ...says });
        }),
      );
      const dialog = await openService("google", /^Google/);
      await userEvent.click(
        await dialog.findByRole("button", { name: "Sign in for Design" }),
      );
      await waitFor(() => expect(said()).toEqual([title]));
      expect(given).toEqual([]);
    },
  );

  it("can't tell when something else the person had is gone", async () => {
    const other = account("made-here", "google", "design@acme.test");
    const { given } = serveSignIn([OUTLOOK], other, [other]);
    const dialog = await openService("google", /^Google/);
    await userEvent.click(
      await dialog.findByRole("button", { name: "Sign in for Design" }),
    );
    await waitFor(() =>
      expect(said()).toEqual(["Connected, but it is still only yours"]),
    );
    expect(given).toEqual([]);
  });

  it("gives nothing when it can't be told what the person had", async () => {
    const other = account("made-here", "google", "design@acme.test");
    const { given } = serveSignIn([GOOGLE], other, [GOOGLE, other]);
    server.use(
      http.get("*/api/integrations/credentials", () =>
        HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    const dialog = await openService("google", /^Google/);
    await userEvent.click(
      await dialog.findByRole("button", { name: "Sign in for Design" }),
    );
    await waitFor(() =>
      expect(toastSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Connected, but it is still only yours",
          description:
            "We couldn't check whether you already had design@acme.test connected, so Design didn't get it. It is on your own list, and you can give it to Design from there.",
          duration: Infinity,
        }),
      ),
    );
    expect(given).toEqual([]);
  });
});
