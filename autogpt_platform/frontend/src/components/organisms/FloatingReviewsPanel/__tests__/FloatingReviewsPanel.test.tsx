import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { expect, test } from "vitest";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { FloatingReviewsPanel } from "../FloatingReviewsPanel";

const review: PendingHumanReviewModel = {
  node_exec_id: "ne-1",
  node_id: "n-1",
  user_id: "u-1",
  graph_exec_id: "run-1",
  graph_id: "g-1",
  graph_version: 1,
  payload: { to: "dana@acme.com" },
  instructions: "Check the email",
  editable: true,
  status: "WAITING",
  created_at: new Date(),
};

test("the builder's review panel sends a note with the answer", async () => {
  const sent: Record<string, unknown>[] = [];
  server.use(
    http.get("*/api/review/execution/run-1", () => HttpResponse.json([review])),
    http.get("*/api/graphs/g-1/executions/run-1", () =>
      HttpResponse.json({ id: "run-1", status: "REVIEW" }),
    ),
    http.post("*/api/review/action", async ({ request }) => {
      const body = (await request.json()) as {
        reviews: Record<string, unknown>[];
      };
      sent.push(...body.reviews);
      return HttpResponse.json({
        approved_count: 0,
        rejected_count: 1,
        failed_count: 0,
      });
    }),
  );
  render(<FloatingReviewsPanel executionId="run-1" graphId="g-1" />);

  await userEvent.click(
    await screen.findByRole("button", { name: "1 Review Pending" }),
  );
  await userEvent.type(
    await screen.findByRole("textbox", { name: "Note" }),
    "Wrong customer",
  );
  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0]).toMatchObject({
    node_exec_id: "ne-1",
    approved: false,
    message: "Wrong customer",
  });
});
