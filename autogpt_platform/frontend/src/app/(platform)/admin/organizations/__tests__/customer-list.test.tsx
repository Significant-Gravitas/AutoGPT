import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { TeamCustomers } from "../components/TeamCustomers/TeamCustomers";
import { findDialog, findRow, SETUP, SETUPS, waiting } from "./setups";

function setup(name: string | null, rest: Partial<typeof SETUP> = {}) {
  const id = name ?? rest.email ?? "nobody";
  return {
    ...SETUP,
    id,
    email: `buyer@${id.toLowerCase().replace(/\W/g, "")}.test`,
    organization_name: name,
    ...rest,
  };
}

const OSPREY = setup("Osprey", {
  state: "name_taken",
  created_at: "2026-12-17T10:00:00Z",
});
const REDBRICK = setup("Redbrick", {
  state: "organization_unavailable",
  tier: "MAX",
  seats: 6,
  created_at: "2026-12-20T10:00:00Z",
});
const SALTMARSH = setup("Saltmarsh", {
  tier: "PRO",
  seats: 4,
  ends_at: "2027-11-01T00:00:00Z",
  created_at: "2026-10-30T10:00:00Z",
});
const MARLOW = setup("Marlow", {
  state: "next_sign_in",
  ends_at: null,
  created_at: "2026-12-09T10:00:00Z",
});
const UNNAMED = setup(null, {
  state: "organization",
  email: "omar@greylag.test",
  ends_at: "2027-03-01T00:00:00Z",
  created_at: "2026-12-23T08:00:00Z",
});
const ALL = [UNNAMED, REDBRICK, OSPREY, MARLOW, SALTMARSH];

function rowNames() {
  return screen
    .queryAllByRole("button", { name: /^Open / })
    .map((button) => button.getAttribute("aria-label")?.replace("Open ", ""));
}

function tab(name: string) {
  return screen.getByRole("tab", { name });
}

function openTab(name: string) {
  fireEvent.mouseDown(tab(name), { button: 0 });
}

beforeEach(() => {
  vi.useFakeTimers({
    now: new Date("2026-12-23T15:00:00Z"),
    toFake: ["Date"],
  });
});

afterEach(() => {
  vi.useRealTimers();
});

describe("The list of team customers", () => {
  it("puts what needs staff first, and counts and orders each tab", async () => {
    waiting(() => ALL);
    render(<TeamCustomers />);
    await findRow("Osprey");
    expect(
      screen.getByRole("heading", { name: "Team customers" }),
    ).toBeDefined();

    // What is stuck, newest first; then the soonest last day.
    expect(rowNames()).toEqual([
      "Redbrick",
      "Osprey",
      "No name yet, omar@greylag.test",
      "Saltmarsh",
      "Marlow",
    ]);
    expect(tab("All 5").getAttribute("aria-selected")).toBe("true");
    openTab("Needs you 2");
    await waitFor(() => expect(rowNames()).toEqual(["Redbrick", "Osprey"]));
    // The longest wait first.
    openTab("Waiting 3");
    await waitFor(() =>
      expect(rowNames()).toEqual([
        "Saltmarsh",
        "Marlow",
        "No name yet, omar@greylag.test",
      ]),
    );
    expect(
      screen.getByText("A setup waits until they sign up, or you cancel it."),
    ).toBeDefined();
  });

  it("says on a row who it is, its state, its plan and its last day", async () => {
    waiting(() => ALL);
    render(<TeamCustomers />);

    const stuck = await findRow("Redbrick");
    expect(stuck.getByText("buyer@redbrick.test")).toBeDefined();
    expect(stuck.getAllByText("Organization not available")).not.toHaveLength(
      0,
    );
    expect(
      stuck.getAllByRole("button", { name: "Choose another" }),
    ).not.toHaveLength(0);
    expect(stuck.getByText("Max, 6 seats")).toBeDefined();
    expect(stuck.getByText("Jun 30, 2027")).toBeDefined();
    const waits = await findRow("Saltmarsh");
    expect(waits.getAllByText("Hasn't signed up, 54 days")).not.toHaveLength(0);
    const unnamed = await findRow("No name yet");
    expect(
      unnamed.getAllByText("No organization yet, saved today"),
    ).not.toHaveLength(0);
    expect((await findRow("Marlow")).getByText("No last day")).toBeDefined();
  });

  it("finds a company by its name or its address, in the tab that is open", async () => {
    waiting(() => ALL);
    render(<TeamCustomers />);
    await findRow("Osprey");
    const search = screen.getByRole("searchbox", { name: "Find a company" });

    fireEvent.change(search, { target: { value: "SALT" } });
    await waitFor(() => expect(rowNames()).toEqual(["Saltmarsh"]));
    fireEvent.change(search, { target: { value: "greylag" } });
    await waitFor(() =>
      expect(rowNames()).toEqual(["No name yet, omar@greylag.test"]),
    );
    fireEvent.change(search, { target: { value: "Acne" } });
    expect(await screen.findByText("No company matches that.")).toBeDefined();
    // The tabs keep their counts.
    expect(tab("All 5")).toBeDefined();
  });

  it("loads every page of setups before it counts them, and shows 25 at a time", async () => {
    const many = Array.from({ length: 63 }, (_, index) =>
      setup(`Company ${index}`),
    );
    waiting(() => many);
    render(<TeamCustomers />);
    await findRow("Company 0");

    expect(tab("All 63")).toBeDefined();
    expect(rowNames()).toHaveLength(25);
    fireEvent.click(screen.getByRole("button", { name: "Show 25 more" }));
    expect(rowNames()).toHaveLength(50);
    fireEvent.click(screen.getByRole("button", { name: "Show 13 more" }));
    expect(rowNames()).toHaveLength(63);
    expect(screen.queryByRole("button", { name: /^Show/ })).toBeNull();
  });

  it("reads the setups again when one left the list while they were read", async () => {
    const many = Array.from({ length: 53 }, (_, index) =>
      setup(`Company ${index}`),
    );
    let reads = 0;
    // The first of them goes after the first page was read, so the one that
    // began the second page is on neither.
    waiting(() => ((reads += 1) === 1 ? many : many.slice(1)));
    render(<TeamCustomers />);
    await findRow("Company 1");

    expect(tab("All 52")).toBeDefined();
    fireEvent.change(
      screen.getByRole("searchbox", { name: "Find a company" }),
      {
        target: { value: "Company 50" },
      },
    );
    await waitFor(() => expect(rowNames()).toEqual(["Company 50"]));
  });

  it("says what an empty tab has nothing of, and opens the first setup", async () => {
    waiting(() => []);
    render(<TeamCustomers />);
    expect(await screen.findByText(/No team customers yet\./)).toBeDefined();
    openTab("Needs you 0");
    expect(await screen.findByText("Nothing needs you.")).toBeDefined();
    openTab("Waiting 0");
    expect(await screen.findByText("Nobody is waiting.")).toBeDefined();
    openTab("All 0");

    fireEvent.click(
      await screen.findByRole("button", { name: "Set up the first one." }),
    );
    expect(await findDialog("Set up a customer")).toBeDefined();
  });

  it("shows no counts while the setups load, and says when they don't", async () => {
    let isDown = true;
    let release = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    waiting(() => [OSPREY]);
    server.use(
      http.get(SETUPS, async () => {
        await held;
        return isDown
          ? HttpResponse.json({ detail: "Down" }, { status: 500 })
          : undefined;
      }),
    );
    render(<TeamCustomers />);
    expect(tab("All")).toBeDefined();
    release();

    const failed = await screen.findByText(
      "Couldn't load the setups that are waiting.",
    );
    expect(screen.queryByText(/No team customers yet/)).toBeNull();
    isDown = false;
    fireEvent.click(
      within(failed.closest("li") as HTMLElement).getByRole("button", {
        name: "Retry",
      }),
    );
    expect(await findRow("Osprey")).toBeDefined();
  });
});
