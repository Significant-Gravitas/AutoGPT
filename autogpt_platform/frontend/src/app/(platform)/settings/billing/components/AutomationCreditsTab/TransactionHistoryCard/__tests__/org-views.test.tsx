import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { TransactionHistoryCard } from "../TransactionHistoryCard";
import { run, topUp } from "./fixtures";

// A team organization's history holds the charges the reader's role covers,
// as the server answers them; the card says which, and who each was for.
const ownRun = {
  ...run,
  id: "execution:own-run",
  transaction_key: "execution:own-run",
  usage_execution_id: "own-run",
  agent_name: "Alpha notes",
  library_agent_id: "alpha-entry",
  execution_status: "COMPLETED",
  initiated_by_user_id: "me",
  initiated_by_name: "Mina",
  initiated_by_you: true,
  team_id: "team-a",
  team_name: "Alpha",
  charges: [
    { ...run.charges[0], block_name: "AITextGeneratorBlock" },
    run.charges[1],
  ],
};

const teammatesRun = {
  ...ownRun,
  id: "execution:their-run",
  transaction_key: "execution:their-run",
  usage_execution_id: "their-run",
  transaction_time: "2026-09-05T09:14:09Z",
  execution_available: false,
  execution_status: null,
  execution_started_at: null,
  initiated_by_user_id: "casey",
  initiated_by_name: "Casey",
  initiated_by_you: false,
};

const withheldRun = {
  ...run,
  id: "charge:5f3a",
  transaction_key: "charge:5f3a",
  agent_name: null,
  library_agent_id: null,
  usage_execution_id: null,
  usage_graph_id: null,
  execution_available: false,
  execution_status: null,
  execution_started_at: null,
  execution_graph_version: null,
  details_hidden: true,
  initiated_by_user_id: "bo",
  initiated_by_name: "Bo",
  initiated_by_you: false,
  team_id: "team-b",
  team_name: "Beta",
  charges: run.charges.map((charge) => ({ ...charge, block_name: null })),
};

function answer(view: string | null, transactions: unknown[]) {
  server.use(
    http.get("*/api/credits/transactions", () =>
      HttpResponse.json({ transactions, next_cursor: null, view }),
    ),
  );
}

async function openReceipt(name: RegExp) {
  fireEvent.click(await screen.findByRole("button", { name }));
}

describe("An organization's history, by role", () => {
  it("shows a member their own charge: its workflow, step, team and run", async () => {
    answer("own", [ownRun]);
    render(<TransactionHistoryCard />);

    expect(
      await screen.findByRole("heading", { name: "Your charges" }),
    ).toBeDefined();
    expect(screen.getByText("Workflow run · You · Alpha")).toBeDefined();
    await openReceipt(/^Open details for Alpha notes, /);
    const receipt = screen.getByRole("region", {
      name: "Alpha notes credit receipt",
    });
    expect(
      within(receipt)
        .getByRole("link", { name: "View task" })
        .getAttribute("href"),
    ).toBe("/library/agents/alpha-entry?activeTab=runs&activeItem=own-run");
    fireEvent.click(
      within(receipt).getByRole("button", { name: "Show charge entries" }),
    );
    expect(
      within(receipt).getByText("Block usage · AI Text Generator"),
    ).toBeDefined();
  });

  it("shows a team admin a teammate's charge in detail, without their run", async () => {
    answer("teams", [teammatesRun, ownRun]);
    render(<TransactionHistoryCard />);

    expect(
      await screen.findByRole("heading", { name: "Charges in your teams" }),
    ).toBeDefined();
    expect(screen.getByText("Workflow run · Casey · Alpha")).toBeDefined();
    const [theirs] = screen.getAllByRole("button", {
      name: /^Open details for Alpha notes, /,
    });
    fireEvent.click(theirs);
    const receipt = screen.getByRole("region", {
      name: "Alpha notes credit receipt",
    });
    expect(
      within(receipt).queryByRole("link", { name: "View task" }),
    ).toBeNull();
    expect(
      within(receipt).getByText("Only the person who ran it can open the run"),
    ).toBeDefined();
    fireEvent.click(
      within(receipt).getByRole("button", { name: "Show charge entries" }),
    );
    expect(
      within(receipt).getByText("Block usage · AI Text Generator"),
    ).toBeDefined();
  });

  it("shows the owner and admins every charge, by person and team", async () => {
    answer("org", [teammatesRun, ownRun]);
    render(<TransactionHistoryCard />);

    expect(
      await screen.findByRole("heading", { name: "Organization charges" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Every change to this organization's credits, with whose work each charge was and its team.",
      ),
    ).toBeDefined();
    expect(screen.getByText("Workflow run · Casey · Alpha")).toBeDefined();
    expect(screen.getByText("Workflow run · You · Alpha")).toBeDefined();
  });

  it("shows a billing manager each charge's money, person and team, not what it was for", async () => {
    answer("billing", [withheldRun]);
    render(<TransactionHistoryCard />);

    expect(
      await screen.findByText(
        "Every change to this organization's credits, with whose work each charge was and its team. What a charge was for is shown only to the person who ran it, their team's admins, and the owner and admins.",
      ),
    ).toBeDefined();
    expect(screen.getByText("Bo · Beta")).toBeDefined();
    expect(screen.queryByRole("link")).toBeNull();
    await openReceipt(/^Open details for Workflow run, /);
    const receipt = screen.getByRole("region", {
      name: "Workflow run credit receipt",
    });
    expect(
      within(receipt).getByText(
        "Only the person who ran it, their team's admins, and the owner and admins see what it was for",
      ),
    ).toBeDefined();
    expect(
      within(receipt).queryByRole("button", { name: "Reference" }),
    ).toBeNull();
    fireEvent.click(
      within(receipt).getByRole("button", { name: "Show charge entries" }),
    );
    const entries = within(receipt).getByRole("table", {
      name: "Recorded charge entries",
    });
    expect(
      within(entries)
        .getAllByRole("cell")
        .map((cell) => cell.textContent),
    ).toContain("Block usage");
  });

  it("says nothing of a billing manager's role on credits added, which were never anything to open", async () => {
    answer("billing", [{ ...topUp, details_hidden: false }]);
    render(<TransactionHistoryCard />);

    await openReceipt(/^Open details for Credits added, /);
    const receipt = screen.getByRole("region", {
      name: "Credits added credit receipt",
    });
    expect(
      within(receipt).queryByText(
        "Your billing role doesn't open workflows or runs",
      ),
    ).toBeNull();
    expect(
      within(receipt).queryByText(
        "Your billing role doesn't open conversations",
      ),
    ).toBeNull();
  });

  it.each(["org", "billing"])(
    "says nothing of a run on credits someone else added, in the %s view",
    async (view) => {
      answer(view, [
        {
          ...topUp,
          details_hidden: false,
          initiated_by_user_id: "casey",
          initiated_by_name: "Casey",
          initiated_by_you: false,
        },
      ]);
      render(<TransactionHistoryCard />);

      await openReceipt(/^Open details for Credits added, /);
      const receipt = screen.getByRole("region", {
        name: "Credits added credit receipt",
      });
      expect(within(receipt).getByText("Last activity")).toBeDefined();
      const runNotes = [
        "Only the person who ran it can open the run",
        "Only its owner can open the conversation",
        "Your billing role doesn't open workflows or runs",
        "Your billing role doesn't open conversations",
      ];
      expect(
        runNotes.filter((note) => within(receipt).queryByText(note)),
      ).toEqual([]);
    },
  );

  it("shows a billing manager their own charge in full, and why it opens nothing", async () => {
    answer("billing", [
      {
        ...ownRun,
        library_agent_id: null,
        execution_available: false,
        execution_status: null,
        execution_started_at: null,
        team_id: null,
        team_name: null,
      },
      withheldRun,
    ]);
    render(<TransactionHistoryCard />);

    expect(
      await screen.findByText("Workflow run · You · Organization"),
    ).toBeDefined();
    expect(screen.queryByRole("link")).toBeNull();
    await openReceipt(/^Open details for Alpha notes, /);
    const receipt = screen.getByRole("region", {
      name: "Alpha notes credit receipt",
    });
    expect(
      within(receipt).getByText(
        "Your billing role doesn't open workflows or runs",
      ),
    ).toBeDefined();
    expect(
      within(receipt).queryByText("Workflow and run unavailable"),
    ).toBeNull();
    fireEvent.click(
      within(receipt).getByRole("button", { name: "Show charge entries" }),
    );
    expect(
      within(receipt).getByText("Block usage · AI Text Generator"),
    ).toBeDefined();
  });

  it("names a former member, who left no name, without naming who they were", async () => {
    answer("org", [{ ...teammatesRun, initiated_by_name: null }]);
    render(<TransactionHistoryCard />);

    expect(
      await screen.findByText("Workflow run · Former member · Alpha"),
    ).toBeDefined();
  });

  it("keeps a personal wallet's history as it was", async () => {
    answer(null, [run]);
    render(<TransactionHistoryCard />);

    expect(
      await screen.findByRole("heading", { name: "Transaction history" }),
    ).toBeDefined();
    expect(
      screen.getByText("Changes to your automation credit balance."),
    ).toBeDefined();
    expect(screen.queryByText(/· You ·/)).toBeNull();
  });

  it.each([
    [
      "own",
      "No charges yet.",
      "Charges for your work in this organization will appear here.",
    ],
    [
      "teams",
      "No charges yet.",
      "Charges for work in your teams, and your own, will appear here.",
    ],
    [
      "org",
      "No transactions yet.",
      "Credits added and charges in this organization will appear here.",
    ],
    [
      "billing",
      "No transactions yet.",
      "Credits added and charges in this organization will appear here.",
    ],
    [
      null,
      "No transactions yet.",
      "Credit purchases and paid activity will appear here.",
    ],
  ])(
    "says what the %s view would hold when empty",
    async (view, title, detail) => {
      answer(view, []);
      render(<TransactionHistoryCard />);

      expect(await screen.findByText(title)).toBeDefined();
      expect(screen.getByText(detail)).toBeDefined();
    },
  );
});
