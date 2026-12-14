import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  within,
  cleanup,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { AdminUserGrantHistory } from "../components/AdminUserGrantHistory";

const topUp = {
  transaction_key: "tx-1",
  transaction_time: "2026-11-23T10:00:00.000Z",
  transaction_type: "TOP_UP",
  amount: 500,
  running_balance: 1500,
  current_balance: 1500,
  description: "Top up",
  usage_graph_id: null,
  usage_execution_id: null,
  usage_node_count: 0,
  usage_starting_time: null,
  user_id: "user-1",
  user_email: "member@example.com",
  reason: null,
  admin_email: null,
  extra_data: null,
};

beforeEach(() => {
  server.use(
    http.get("*/credits/admin/users_history", () =>
      HttpResponse.json({
        history: [topUp],
        pagination: {
          total_items: 1,
          total_pages: 1,
          current_page: 1,
          page_size: 15,
        },
      }),
    ),
  );
});

afterEach(() => {
  cleanup();
});

async function openSpendingTable() {
  // A server component: Next awaits it and renders what it returns.
  render(await AdminUserGrantHistory({ initialPage: 1 }));
}

describe("admin spending table", () => {
  it("labels the starting balance as computed and explains how", async () => {
    const user = userEvent.setup();
    await openSpendingTable();

    const header = screen.getByRole("columnheader", {
      name: /Starting Balance \(computed\)/,
    });
    await user.hover(
      within(header).getByRole("button", { name: "More information" }),
    );

    const explanations = await screen.findAllByText(
      "Worked out as Ending Balance minus Amount. It is not stored in the ledger.",
    );
    expect(explanations.length).toBeGreaterThan(0);
  });

  it("shows the starting balance as the ending balance minus the amount", async () => {
    await openSpendingTable();

    const row = screen.getByRole("row", { name: /member@example.com/ });
    const cells = within(row).getAllByRole("cell");
    expect(cells[5].textContent).toBe("$10");
    expect(cells[7].textContent).toBe("$15");
  });
});
