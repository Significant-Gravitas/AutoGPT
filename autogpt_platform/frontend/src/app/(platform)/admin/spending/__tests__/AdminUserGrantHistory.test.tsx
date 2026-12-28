import { server } from "@/mocks/mock-server";
import { render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, it } from "vitest";
import { AdminUserGrantHistory } from "../components/AdminUserGrantHistory";

const EXPLANATION =
  "Worked out from Ending Balance by undoing this row's Amount: money added is taken off, money spent is added back. It is not stored in the ledger.";

function transaction(overrides: Record<string, unknown>) {
  return {
    transaction_time: "2026-11-23T10:00:00.000Z",
    current_balance: 1500,
    description: "",
    usage_graph_id: null,
    usage_execution_id: null,
    usage_node_count: 0,
    usage_starting_time: null,
    user_id: "user-1",
    reason: null,
    admin_email: null,
    extra_data: null,
    ...overrides,
  };
}

const topUp = transaction({
  transaction_key: "tx-1",
  transaction_type: "TOP_UP",
  amount: 500,
  running_balance: 1500,
  user_email: "buyer@example.com",
});

const usage = transaction({
  transaction_key: "tx-2",
  transaction_time: "2026-11-23T11:00:00.000Z",
  transaction_type: "USAGE",
  amount: -500,
  running_balance: 1500,
  user_id: "user-2",
  user_email: "spender@example.com",
});

beforeEach(() => {
  server.use(
    http.get("*/credits/admin/users_history", () =>
      HttpResponse.json({
        history: [topUp, usage],
        pagination: {
          total_items: 2,
          total_pages: 1,
          current_page: 1,
          page_size: 15,
        },
      }),
    ),
  );
});

async function openSpendingTable() {
  // A server component: Next awaits it and renders what it returns.
  render(await AdminUserGrantHistory({ initialPage: 1 }));
}

function cellUnder(email: string, header: RegExp) {
  const headers = screen.getAllByRole("columnheader");
  const column = headers.findIndex((cell) =>
    header.test(cell.textContent ?? ""),
  );
  const row = screen.getByRole("row", { name: new RegExp(email) });
  return within(row).getAllByRole("cell")[column].textContent;
}

describe("admin spending table", () => {
  it("explains the computed starting balance when its header is hovered", async () => {
    const user = userEvent.setup();
    await openSpendingTable();

    await user.hover(screen.getByRole("button", { name: "Starting Balance" }));

    const explanations = await screen.findAllByText(EXPLANATION);
    expect(explanations.length).toBeGreaterThan(0);
  });

  it("explains the computed starting balance to keyboard users", async () => {
    const user = userEvent.setup();
    await openSpendingTable();

    const header = screen.getByRole("columnheader", {
      name: "Starting Balance",
    });
    const trigger = within(header).getByRole("button", {
      name: "Starting Balance",
    });
    for (let i = 0; i < 30 && document.activeElement !== trigger; i++) {
      await user.tab();
    }
    expect(document.activeElement).toBe(trigger);

    expect((await screen.findByRole("tooltip")).textContent).toBe(EXPLANATION);
  });

  it("takes money added off the ending balance and adds money spent back", async () => {
    await openSpendingTable();

    expect(cellUnder("buyer@example.com", /^Amount$/)).toBe("$5");
    expect(cellUnder("buyer@example.com", /^Starting Balance/)).toBe("$10");
    expect(cellUnder("buyer@example.com", /^Ending Balance$/)).toBe("$15");

    expect(cellUnder("spender@example.com", /^Amount$/)).toBe("$5");
    expect(cellUnder("spender@example.com", /^Starting Balance/)).toBe("$20");
    expect(cellUnder("spender@example.com", /^Ending Balance$/)).toBe("$15");
  });
});
