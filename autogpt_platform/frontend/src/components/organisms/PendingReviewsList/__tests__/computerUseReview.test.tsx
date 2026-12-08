import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";
import { getPostV2ProcessReviewActionMockHandler200 } from "@/app/api/__generated__/endpoints/executions/executions.msw";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import type { ReviewRequest } from "@/app/api/__generated__/models/reviewRequest";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { PendingReviewsList } from "../PendingReviewsList";

const { toastSpy } = vi.hoisted(() => ({ toastSpy: vi.fn() }));
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: toastSpy,
  useToast: () => ({ toast: toastSpy, dismiss: vi.fn() }),
}));

// A chat's review of a computer-use call, as the server builds its row
// (backend computer_use_review_test pins the same shape).
const USE_NODE = "copilot-computer-local_pc_computer:use@machine-1";
const SCRIPT_NODE =
  "copilot-computer-local_pc_computer:run_script:script@machine-1";

function seeTheScreen(
  overrides: Partial<PendingHumanReviewModel> = {},
): PendingHumanReviewModel {
  return {
    node_exec_id: `${USE_NODE}:1a2b3c4d`,
    node_id: USE_NODE,
    user_id: "u-1",
    session_id: "s-1",
    instructions: "Use your computer “OFFICE-PC”",
    editable: false,
    status: "WAITING",
    created_at: new Date(),
    payload: {
      headline: {
        ask: "Use your computer",
        object: "OFFICE-PC",
        object_key: null,
      },
      reason:
        "Otto can see what is on this computer's screen, and click and type in its apps. That reaches past the folder you shared, so he asks first.",
      cannot_be_undone: false,
      tool: "get_window_state",
      arguments: { pid: 4821, window_id: 12 },
      remember: true,
      computer: "OFFICE-PC",
      replays: "local_pc_computer",
      timeout_seconds: null,
    },
    ...overrides,
  };
}

function runAScript(): PendingHumanReviewModel {
  const review = seeTheScreen();
  return {
    ...review,
    node_exec_id: `${SCRIPT_NODE}:5e6f7a8b`,
    node_id: SCRIPT_NODE,
    instructions: "Run a script on your computer “return 1;”",
    payload: {
      ...(review.payload as Record<string, unknown>),
      headline: {
        ask: "Run a script on your computer",
        object: "return 1;",
        object_key: null,
      },
      reason:
        "`run_script` runs this script, which drives apps and can save a screenshot to any file. That reaches past the folders you shared, so Otto asks first.",
      tool: "run_script",
      arguments: { script: "return 1;" },
      remember: false,
    },
  };
}

function captureReviewAction() {
  const captured: { body?: ReviewRequest } = {};
  server.use(
    getPostV2ProcessReviewActionMockHandler200(async (info) => {
      captured.body = (await info.request.json()) as ReviewRequest;
      return { approved_count: 1, rejected_count: 0, failed_count: 0 };
    }),
  );
  return captured;
}

test("a computer-use review reads for someone who has never seen a workflow", () => {
  const { container } = render(
    <PendingReviewsList reviews={[seeTheScreen()]} />,
  );

  expect(screen.getByText("Use your computer “OFFICE-PC”")).toBeDefined();
  expect(
    screen.getByText(/Otto can see what is on this computer's screen/),
  ).toBeDefined();
  // The call, as the tool and its arguments in plain fields.
  expect(screen.getByText("Tool")).toBeDefined();
  expect(screen.getByText("get_window_state")).toBeDefined();
  expect(screen.getByText("Pid")).toBeDefined();
  expect(screen.getByText("4821")).toBeDefined();
  expect(screen.getByText("Window ID")).toBeDefined();
  expect(screen.getByText("Allow for the rest of this chat")).toBeDefined();

  const text = container.textContent ?? "";
  // No node, no id, no JSON, and nothing to edit.
  expect(text).not.toMatch(/node/i);
  expect(text).not.toContain("copilot-computer");
  expect(text).not.toContain("machine-1");
  expect(text).not.toContain("{");
  expect(text).not.toContain("replays");
  expect(
    screen.queryByText("Auto-approve future executions of this node"),
  ).toBeNull();
  expect(container.querySelector("input, textarea")).toBeNull();
});

test("the switch is on as the card opens for screen control, and its yes is sent", async () => {
  const captured = captureReviewAction();
  render(<PendingReviewsList reviews={[seeTheScreen()]} />);

  expect(screen.getByRole("switch").getAttribute("aria-checked")).toBe("true");
  await userEvent.click(screen.getByRole("button", { name: "Approve" }));

  await waitFor(() => expect(captured.body).toBeDefined());
  expect(captured.body?.reviews).toEqual([
    {
      node_exec_id: `${USE_NODE}:1a2b3c4d`,
      approved: true,
      auto_approve_future: true,
    },
  ]);
});

test("with the switch turned off the yes is for the one call, as it was shown", async () => {
  const captured = captureReviewAction();
  const review = seeTheScreen();
  render(<PendingReviewsList reviews={[review]} />);

  await userEvent.click(screen.getByRole("switch"));
  expect(screen.getByRole("switch").getAttribute("aria-checked")).toBe("false");
  await userEvent.click(screen.getByRole("button", { name: "Approve" }));

  await waitFor(() => expect(captured.body).toBeDefined());
  expect(captured.body?.reviews).toEqual([
    {
      node_exec_id: `${USE_NODE}:1a2b3c4d`,
      approved: true,
      auto_approve_future: false,
      reviewed_data: review.payload,
    },
  ]);
});

test("a no remembers nothing, whatever the switch says", async () => {
  const captured = captureReviewAction();
  render(<PendingReviewsList reviews={[seeTheScreen()]} />);

  await userEvent.click(screen.getByRole("button", { name: "Reject" }));

  await waitFor(() => expect(captured.body).toBeDefined());
  expect(captured.body?.reviews[0].approved).toBe(false);
  expect(captured.body?.reviews[0].auto_approve_future).toBe(false);
});

test("a call that reaches the disk opens with its switch off", () => {
  render(<PendingReviewsList reviews={[runAScript()]} />);

  expect(
    screen.getByText("Run a script on your computer “return 1;”"),
  ).toBeDefined();
  expect(screen.getByText("Script")).toBeDefined();
  expect(screen.getByText("return 1;")).toBeDefined();
  expect(screen.getByRole("switch").getAttribute("aria-checked")).toBe("false");
});

test("a call that can't be undone says so", () => {
  const review = seeTheScreen();
  render(
    <PendingReviewsList
      reviews={[
        {
          ...review,
          payload: {
            ...(review.payload as Record<string, unknown>),
            cannot_be_undone: true,
          },
        },
      ]}
    />,
  );

  expect(screen.getByText("Can't be undone")).toBeDefined();
});

test("a list among the arguments is shown as its values, not as JSON", () => {
  const review = seeTheScreen();
  const { container } = render(
    <PendingReviewsList
      reviews={[
        {
          ...review,
          payload: {
            ...(review.payload as Record<string, unknown>),
            tool: "dry_run_skill",
            arguments: {
              recording_id: "rec_2",
              urls: ["https://a.example", "https://b.example"],
              data_rows: [{ first_name: "Alice" }, { first_name: "Bob" }],
            },
          },
        },
      ]}
    />,
  );

  expect(
    screen.getByText("https://a.example, https://b.example"),
  ).toBeDefined();
  expect(screen.getByText("Alice")).toBeDefined();
  expect(screen.getByText("Bob")).toBeDefined();
  expect(container.textContent ?? "").not.toMatch(/[[\]{}"]/);
});

test("another kind of review beside it keeps its own words", () => {
  render(
    <PendingReviewsList
      reviews={[
        seeTheScreen(),
        {
          node_exec_id: "copilot-mcp-example.com:9z8y7x6w",
          node_id: "copilot-mcp-example.com",
          user_id: "u-1",
          session_id: "s-1",
          instructions: "Run MCP tool 'send' on example.com?",
          editable: true,
          status: "WAITING",
          created_at: new Date(),
          payload: { tool: "send" },
        },
      ]}
    />,
  );

  expect(screen.getByText("Allow for the rest of this chat")).toBeDefined();
  expect(
    screen.getByText("Auto-approve future executions of this node"),
  ).toBeDefined();
  expect(
    screen.getByText(/turn auto-approval on or off using the toggle/),
  ).toBeDefined();
  const [computerUse, other] = screen.getAllByRole("switch");
  expect(computerUse.getAttribute("aria-checked")).toBe("true");
  expect(other.getAttribute("aria-checked")).toBe("false");
});
