import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import { CHAT_SESSION, folder } from "../../ApprovalQueue/__tests__/fixtures";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CopilotPendingReviews } from "../CopilotPendingReviews";

// A reloaded page learns the chat's organization, then its team, and reads the
// chat's list again under each.
const SCOPES = ["", "org-1", "org-1/team-1"] as const;
type Scope = (typeof SCOPES)[number];

const alpha = folder("a", "Alpha");
const beta = folder("b", "Beta");
const gamma = folder("c", "Gamma");

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
});

afterEach(() => {
  vi.useRealTimers();
});

test("waiting cards stay answerable while the page learns the chat's organization and team", async () => {
  const lists = serveLists();
  const { rerender } = renderChat("");
  lists.answer("", [alpha]);
  await waitFor(() => expect(approveButtons()).toHaveLength(1));

  rerender(<Chat scope="org-1" />);
  await waitFor(() => expect(lists.reads).toContain("org-1"));
  expect(approveButtons()).toHaveLength(1);
  lists.answer("org-1", [alpha, beta]);
  await waitFor(() => expect(approveButtons()).toHaveLength(2));

  rerender(<Chat scope="org-1/team-1" />);
  await waitFor(() => expect(lists.reads).toContain("org-1/team-1"));
  expect(approveButtons()).toHaveLength(2);
  lists.answer("org-1/team-1", [alpha, beta, gamma]);
  await waitFor(() => expect(approveButtons()).toHaveLength(3));

  expect(screen.queryByText("· Answered elsewhere")).toBeNull();
});

test("a list that couldn't be read leaves its cards waiting, and is read again", async () => {
  const lists = serveLists();
  const { rerender } = renderChat("");
  lists.answer("", [alpha, beta]);
  await waitFor(() => expect(approveButtons()).toHaveLength(2));

  rerender(<Chat scope="org-1/team-1" />);
  await waitFor(() => expect(lists.reads).toContain("org-1/team-1"));
  lists.answer("org-1/team-1", null);
  const readsBefore = lists.reads.length;
  await act(() => vi.advanceTimersByTimeAsync(2500));

  expect(lists.reads.length).toBeGreaterThan(readsBefore);
  expect(approveButtons()).toHaveLength(2);
  expect(screen.queryByText("· Answered elsewhere")).toBeNull();
});

test("a card that the list under the chat's team leaves out reads Answered elsewhere", async () => {
  const lists = serveLists();
  const { rerender } = renderChat("");
  lists.answer("", [alpha, beta]);
  await waitFor(() => expect(approveButtons()).toHaveLength(2));

  rerender(<Chat scope="org-1/team-1" />);
  lists.answer("org-1/team-1", [beta]);

  expect(await screen.findByText("· Answered elsewhere")).toBeDefined();
  expect(approveButtons()).toHaveLength(1);
});

type List = PendingHumanReviewModel[] | null;

// Each scope's list loads until the test answers it; null fails the read.
function serveLists() {
  const reads: Scope[] = [];
  const answers = {} as Record<Scope, (list: List) => void>;
  const lists = Object.fromEntries(
    SCOPES.map((scope) => [
      scope,
      new Promise<List>((resolve) => {
        answers[scope] = resolve;
      }),
    ]),
  );
  server.use(
    http.get(`*/api/review/session/${CHAT_SESSION}`, async ({ request }) => {
      const scope = ["X-Org-Id", "X-Team-Id"]
        .flatMap((name) => request.headers.get(name) || [])
        .join("/") as Scope;
      reads.push(scope);
      const list = await lists[scope];
      return list
        ? HttpResponse.json(list)
        : HttpResponse.json({ detail: "down" }, { status: 500 });
    }),
  );
  return {
    reads,
    answer: (scope: Scope, list: List) => answers[scope](list),
  };
}

function renderChat(scope: Scope) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(<Chat scope={scope} />, { queryClient });
}

function Chat({ scope }: { scope: Scope }) {
  const [organizationId = null, teamId = null] = scope
    .split("/")
    .filter(Boolean);
  return (
    <CopilotChatActionsProvider onSend={vi.fn()} onBackendTurn={vi.fn()}>
      <CopilotPendingReviews
        organizationId={organizationId}
        teamId={teamId}
        chatSessionId={CHAT_SESSION}
        pollWhileEmpty={false}
      />
    </CopilotChatActionsProvider>
  );
}

function approveButtons() {
  return screen.queryAllByRole("button", { name: "Approve" });
}
