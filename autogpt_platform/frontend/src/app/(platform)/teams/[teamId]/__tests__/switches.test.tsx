import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { server } from "@/mocks/mock-server";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";

import { DESIGN } from "../../__tests__/fixtures";
import {
  MANAGES,
  SLACK,
  STRIPE,
  renderExpertsTab,
  serveTeamExperts,
  teamExpert,
} from "./experts";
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

const QUINN = teamExpert("Quinn", { connected_providers: ["stripe"] });
const PATH =
  "*/api/orgs/:orgId/workspaces/:teamId/experts/:expertId/connections";

const REFUSED = [
  "Couldn't change what Quinn uses",
  "Please try again.",
] as const;
const unknown = (service: string) =>
  [
    `We couldn't check whether the change to ${service} was saved`,
    "Load this page again to see.",
  ] as const;

// Once the list is closed there is no switch to try again with.
const asItWas = (service: string) =>
  [REFUSED[0], `${service} is as it was.`] as const;

type Said = readonly [string, string] | null;

function gate() {
  let open = () => {};
  const opened = new Promise<void>((resolve) => {
    open = resolve;
  });
  return { open: () => open(), opened };
}

/** Quinn uses Stripe and not Slack, until the server has changed it. */
async function openSheet() {
  serveTeam({ team: { ...DESIGN, is_team_admin: true } });
  serveTeamExperts({
    experts: [QUINN],
    connections: [STRIPE, SLACK],
    uses: { [QUINN.id]: [STRIPE.id] },
  });
  renderExpertsTab();
  await userEvent.click(await screen.findByTitle("What can Quinn use?"));
  const sheet = within(
    await screen.findByRole("dialog", { name: "What can Quinn use?" }),
  );
  return {
    sheet,
    slack: await sheet.findByRole("switch", { name: /^Quinn can use Slack, / }),
    stripe: await sheet.findByRole("switch", {
      name: /^Quinn can use Stripe, /,
    }),
  };
}

const listOf = (connections: { id: string }[]) =>
  HttpResponse.json({ permissions: MANAGES, connections });

describe("Switching what a team's expert can use", () => {
  beforeEach(() => {
    toastSpy.mockClear();
    signInAs(NADIA);
  });
  afterEach(signOut);

  // Pressed, what the server answers, whether it is on there by then (null:
  // that can't be read), whether it is on here, and what is said.
  const ANSWERS: [boolean, number, boolean | null, boolean, Said][] = [
    [true, 200, true, true, null],
    [true, 400, false, false, REFUSED],
    [true, 404, false, false, REFUSED],
    [true, 404, true, true, null],
    [true, 502, true, true, null],
    [true, 502, false, false, REFUSED],
    [true, 502, null, false, unknown("Slack")],
    [false, 204, false, false, null],
    [false, 400, true, true, REFUSED],
    [false, 404, false, false, null],
    [false, 404, true, true, REFUSED],
    [false, 404, null, true, unknown("Stripe")],
    [false, 502, false, false, null],
    [false, 502, true, true, REFUSED],
    [false, 502, null, true, unknown("Stripe")],
  ];

  describe.each([true, false])("with the list open: %s", (isOpen) => {
    it.each(ANSWERS)(
      "on: %s, answered %i, on there: %s",
      async (isOn, status, isOnThere, isOnHere, said) => {
        const { sheet, slack, stripe } = await openSheet();
        const pressed = isOn ? slack : stripe;
        const connection = isOn ? SLACK : STRIPE;
        const other = isOn ? [STRIPE] : [];
        const { open, opened } = gate();
        async function answer() {
          await opened;
          server.use(
            http.get(PATH, () =>
              isOnThere === null
                ? HttpResponse.json({ detail: "Down" }, { status: 400 })
                : listOf([...other, ...(isOnThere ? [connection] : [])]),
            ),
          );
          if (status === 200) return listOf([...other, connection]);
          if (status === 204) return new HttpResponse(null, { status });
          return HttpResponse.json({ detail: "No" }, { status });
        }
        server.use(http.post(PATH, answer), http.delete(`${PATH}/:id`, answer));

        await userEvent.click(pressed);
        expect(pressed.getAttribute("aria-checked")).toBe(String(isOn));
        if (!isOpen) {
          await userEvent.click(sheet.getByRole("button", { name: "Done" }));
          await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
        }
        open();

        if (isOpen) {
          await waitFor(() =>
            expect(pressed).toHaveProperty("disabled", false),
          );
          expect(pressed.getAttribute("aria-checked")).toBe(String(isOnHere));
          expect(
            sheet.queryAllByRole("alert").map((alert) => alert.textContent),
          ).toEqual(said ? [said.join(". ")] : []);
          expect(toastSpy).not.toHaveBeenCalled();
          return;
        }
        if (said)
          await waitFor(() =>
            expect(toastSpy).toHaveBeenCalledExactlyOnceWith(
              expect.objectContaining({
                title: said[0],
                description:
                  said === REFUSED
                    ? asItWas(isOn ? "Slack" : "Stripe")[1]
                    : said[1],
                variant: "destructive",
              }),
            ),
          );
        await userEvent.click(await screen.findByTitle("What can Quinn use?"));
        const again = within(await screen.findByRole("dialog"));
        const name = isOn
          ? /^Quinn can use Slack, /
          : /^Quinn can use Stripe, /;
        await waitFor(async () =>
          expect(
            (await again.findByRole("switch", { name })).getAttribute(
              "aria-checked",
            ),
          ).toBe(String(isOnHere)),
        );
        if (!said) expect(toastSpy).not.toHaveBeenCalled();
      },
    );
  });

  it("names both in one message when two fail after the list was closed", async () => {
    const { sheet, slack, stripe } = await openSheet();
    const { open, opened } = gate();
    async function refuse() {
      await opened;
      return HttpResponse.json({ detail: "No" }, { status: 400 });
    }
    server.use(http.post(PATH, refuse), http.delete(`${PATH}/:id`, refuse));
    await userEvent.click(slack);
    await userEvent.click(stripe);
    await userEvent.click(sheet.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    open();
    await waitFor(() =>
      expect(toastSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          title: REFUSED[0],
          description: expect.stringMatching(
            /^(Slack and Stripe|Stripe and Slack) are as they were\.$/,
          ),
        }),
      ),
    );
    const keys = (
      toastSpy.mock.calls as unknown as [{ replaceKey: string }][]
    ).map(([{ replaceKey }]) => replaceKey);
    expect(new Set(keys).size).toBe(1);
  });

  it("names both, too, when they were pressed in two openings", async () => {
    const first = await openSheet();
    const { open, opened } = gate();
    async function refuse() {
      await opened;
      return HttpResponse.json({ detail: "No" }, { status: 400 });
    }
    server.use(http.post(PATH, refuse), http.delete(`${PATH}/:id`, refuse));
    await userEvent.click(first.slack);
    await userEvent.click(first.sheet.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await userEvent.click(await screen.findByTitle("What can Quinn use?"));
    const again = within(await screen.findByRole("dialog"));
    await userEvent.click(
      await again.findByRole("switch", { name: /^Quinn can use Stripe, / }),
    );
    await userEvent.click(again.getByRole("button", { name: "Done" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    open();
    await waitFor(() =>
      expect(toastSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          description: expect.stringMatching(
            /^(Slack and Stripe|Stripe and Slack) are as they were\.$/,
          ),
        }),
      ),
    );
  });

  it.each([
    [402, "Acme's plan has ended. Ask its owner to renew it."],
    [403, "Only Design's team admins manage its experts."],
  ])(
    "says the server's reason after the list was closed: %i",
    async (status, detail) => {
      const { sheet, stripe } = await openSheet();
      const { open, opened } = gate();
      server.use(
        http.delete(`${PATH}/:id`, async () => {
          await opened;
          return HttpResponse.json({ detail }, { status });
        }),
      );
      await userEvent.click(stripe);
      await userEvent.click(sheet.getByRole("button", { name: "Done" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      open();
      await waitFor(() =>
        expect(toastSpy).toHaveBeenCalledWith(
          expect.objectContaining({
            title: REFUSED[0],
            description: `Stripe is as it was. ${detail}`,
          }),
        ),
      );
    },
  );

  it("forgets what it said once the message is closed, and names a service once", async () => {
    const shown = () =>
      (
        toastSpy.mock.calls as unknown as [
          { description: string; onDismiss: () => void },
        ][]
      ).map(([each]) => each);
    async function failAfterClosing(
      sheet: ReturnType<typeof within>,
      name: RegExp,
    ) {
      const count = shown().length;
      const { open, opened } = gate();
      async function refuse() {
        await opened;
        return HttpResponse.json({ detail: "No" }, { status: 400 });
      }
      server.use(http.post(PATH, refuse), http.delete(`${PATH}/:id`, refuse));
      await userEvent.click(await sheet.findByRole("switch", { name }));
      await userEvent.click(sheet.getByRole("button", { name: "Done" }));
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
      open();
      await waitFor(() => expect(shown()).toHaveLength(count + 1));
    }
    async function openAgain() {
      await userEvent.click(await screen.findByTitle("What can Quinn use?"));
      return within(await screen.findByRole("dialog"));
    }

    const { sheet } = await openSheet();
    await failAfterClosing(sheet, /^Quinn can use Slack, /);
    await failAfterClosing(await openAgain(), /^Quinn can use Slack, /);
    expect(shown().at(-1)?.description).toBe("Slack is as it was.");
    shown().at(-1)?.onDismiss();
    await failAfterClosing(await openAgain(), /^Quinn can use Stripe, /);
    expect(shown().at(-1)?.description).toBe("Stripe is as it was.");
  });

  it("leaves another switch alone when an older answer comes after it", async () => {
    const { slack, stripe } = await openSheet();
    const { open, opened } = gate();
    server.use(
      http.get(PATH, () =>
        HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
      http.post(PATH, async () => {
        await opened;
        // Written before Stripe was taken away.
        return listOf([STRIPE, SLACK]);
      }),
      http.delete(`${PATH}/:id`, () => new HttpResponse(null, { status: 204 })),
    );
    await userEvent.click(slack);
    await userEvent.click(stripe);
    await waitFor(() => expect(stripe).toHaveProperty("disabled", false));
    expect(stripe.getAttribute("aria-checked")).toBe("false");
    open();
    await waitFor(() => expect(slack).toHaveProperty("disabled", false));
    expect(slack.getAttribute("aria-checked")).toBe("true");
    expect(stripe.getAttribute("aria-checked")).toBe("false");
  });

  it("keeps what it said of one when another is switched", async () => {
    const { sheet, slack, stripe } = await openSheet();
    server.use(
      http.post(PATH, () =>
        HttpResponse.json({ detail: "No" }, { status: 400 }),
      ),
    );
    await userEvent.click(slack);
    const line = REFUSED.join(". ");
    expect((await sheet.findByRole("alert")).textContent).toBe(line);
    await userEvent.click(stripe);
    await waitFor(() => expect(stripe).toHaveProperty("disabled", false));
    expect(sheet.getByRole("alert").textContent).toBe(line);
  });
});
