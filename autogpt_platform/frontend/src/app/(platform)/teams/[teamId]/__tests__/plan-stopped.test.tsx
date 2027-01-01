import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  PLAN_LINE,
  RUNNING,
  STOPPED,
  servePlan,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { screen, waitFor, within } from "@/tests/integrations/test-utils";

import { renderPage } from "../../__tests__/render-page";
import TeamPlacePage from "../page";
import {
  GRACE,
  chat,
  expert,
  serveTeam,
  signInAs,
  signOut,
  workflow,
} from "./place";

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useParams: () => ({ teamId: "team-design" }),
    useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
    usePathname: () => "/teams/team-design",
    useSearchParams: () => new URLSearchParams(),
  };
});

type Plan = Parameters<typeof servePlan>;
type Place = NonNullable<Parameters<typeof serveTeam>[0]>;

function openPage(place: Place, ...plan: Plan) {
  serveTeam(place);
  servePlan(...plan);
  const queryClient = new QueryClient();
  renderPage(<TeamPlacePage />, { queryClient });
  return queryClient;
}

async function box(name: string) {
  return within(await screen.findByRole("region", { name }));
}

/** The controls that are off, by the name each has. */
function whatIsOff() {
  return screen
    .getAllByTestId("read-only-reason")
    .flatMap((wrapper) => within(wrapper).getAllByRole("button"))
    .map((button) => {
      expect((button as HTMLButtonElement).disabled).toBe(true);
      return button.getAttribute("aria-label") ?? button.textContent;
    });
}

/** The page once everything it asked for is on screen, the plan included. */
async function settled(queryClient: QueryClient) {
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
}

beforeEach(() => {
  // The day the plan ended gets its year once that is over.
  vi.useFakeTimers({
    now: new Date("2026-12-23T15:00:00Z"),
    toFake: ["Date"],
  });
  signInAs(GRACE);
});

afterEach(() => {
  vi.useRealTimers();
  signOut();
});

describe("A team's page once the plan has stopped", () => {
  it.each(STOPPED)(
    "starts no chat and no workflow (%s), and says why once",
    async (state, reason) => {
      openPage(
        {
          experts: [expert("Alex")],
          chats: [chat({ id: "a", title: "Launch page copy" })],
        },
        state,
      );

      expect(
        await screen.findByRole("button", { name: /^Ask Nicholas/ }),
      ).toBeDefined();
      expect(await screen.findByText("No workflows yet")).toBeDefined();
      await (await box("Only you")).findByText("Alex");
      expect(whatIsOff()).toEqual(["Otto", "Alex", "New workflow"]);
      expect(
        screen.getAllByRole("button", { name: /^Ask Nicholas/ }),
      ).toHaveLength(1);
      await userEvent.hover(screen.getAllByTestId("read-only-reason")[0]);
      expect((await screen.findAllByText(reason)).length).toBeGreaterThan(0);

      // What is there stays open to read, and the team can still be left.
      expect(
        (await box("Only you")).getByRole("link", { name: /Launch page copy/ }),
      ).toBeDefined();
      expect(
        screen.getByRole<HTMLButtonElement>("button", { name: "Leave Design" })
          .disabled,
      ).toBe(false);
    },
  );

  it.each(RUNNING)(
    "switches nothing off while work can start (%s)",
    async (state) => {
      const queryClient = openPage({ experts: [expert("Alex")] }, state);

      expect(await screen.findByText("No workflows yet")).toBeDefined();
      await settled(queryClient);
      expect(screen.queryByTestId("read-only-reason")).toBeNull();
      expect(
        screen.queryByRole("button", { name: /^Ask Nicholas/ }),
      ).toBeNull();
    },
  );

  it("lets a chat start on the person's own AI connection without a plan, not once it has ended", async () => {
    openPage({}, "none", { hasOwnConnection: true });
    const team = await box("Everyone in Design");
    expect(
      await team.findByRole("button", { name: /^Ask Nicholas/ }),
    ).toBeDefined();
    expect(whatIsOff()).toEqual(["New workflow"]);
    expect(
      await team.findByText(
        /^Acme has no plan yet\. Workflows start when it has one/,
      ),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Nothing here yet. Start a chat and it shows up in this box.",
      ),
    ).toBeDefined();
  });

  it("says why workflows don't start under the team's own ones too", async () => {
    openPage(
      { workflows: [workflow({ id: "w", name: "Brand audit" })] },
      "none",
      { hasOwnConnection: true },
    );
    const team = await box("Everyone in Design");

    expect(await team.findByText("Brand audit")).toBeDefined();
    expect(
      await team.findByText(
        /^Acme has no plan yet\. Workflows start when it has one/,
      ),
    ).toBeDefined();
    expect(
      screen.getAllByRole("button", { name: /^Ask Nicholas/ }),
    ).toHaveLength(1);
  });

  it("doesn't tell anyone to start a chat while chats are off", async () => {
    openPage({}, "ended");

    expect(await screen.findByText(PLAN_LINE)).toBeDefined();
    expect(await screen.findByText("Nothing here yet.")).toBeDefined();
    expect(screen.queryByText(/Start a chat and it shows up/)).toBeNull();
  });

  it("keeps every chat off once the plan has ended, whatever it would run on", async () => {
    openPage({}, "ended", { hasOwnConnection: true });
    expect(await screen.findByText(PLAN_LINE)).toBeDefined();
    expect(whatIsOff()).toContain("Otto");
  });

  it("says it on the Workflows tab, where Chat and New workflow are off", async () => {
    openPage(
      { workflows: [workflow({ id: "w", name: "Brand audit" })] },
      "ended",
    );
    await userEvent.click(
      await screen.findByRole("tab", { name: "Workflows" }),
    );

    expect(await screen.findByText("Brand audit")).toBeDefined();
    expect(await screen.findByText(PLAN_LINE)).toBeDefined();
    expect(whatIsOff()).toEqual(["New workflow", "Chat"]);
    expect(screen.getByRole("button", { name: "See tasks" })).toBeDefined();
  });

  it("says nothing on Members, where everything works", async () => {
    openPage({}, "ended");
    await userEvent.click(await screen.findByRole("tab", { name: "Members" }));

    expect(await screen.findByText("Lee Chen")).toBeDefined();
    expect(screen.queryByText(PLAN_LINE)).toBeNull();
    expect(screen.queryByTestId("read-only-reason")).toBeNull();
  });
});
