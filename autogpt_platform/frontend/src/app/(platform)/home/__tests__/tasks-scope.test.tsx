import userEvent from "@testing-library/user-event";
import { act } from "react";
import { delay, http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { getGetHomeFeedMockHandler200 } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { useResetOnScopeSwitch } from "@/providers/org-team/useResetOnScopeSwitch";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { HomeTasksFeed } from "../components/HomeTasksFeed/HomeTasksFeed";
import {
  NOW,
  approvalsCard,
  askCard,
  emailPart,
  homeFeed,
  taskView,
} from "../components/HomeTasksFeed/__fixtures__/feeds";
import { fakeSuggestions } from "./renderTasksFeed";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

// Home's tasks belong to the organization and team in view: an answer goes
// out for the card's own, and a switch shows the new one's tasks only.

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
});

afterEach(() => {
  vi.useRealTimers();
  getQueryClient().clear();
});

/** Home as the app holds it: the feed, and dev's reset on a scope switch,
 *  which empties the app's own query client. */
function ScopedHome() {
  useResetOnScopeSwitch();
  return (
    <HomeTasksFeed
      suggestions={fakeSuggestions()}
      canStartIdeas
      onMessageExpert={() => undefined}
    />
  );
}

function questionFeed(title: string) {
  const task = taskView(`t-${title}`, { title });
  return homeFeed({ cards: [askCard("question", task, `${title}?`)] });
}

describe("a switch to another team", () => {
  test("shows that team's tasks, and none of the last one's", async () => {
    useOrgTeamStore.setState({
      activeOrgID: "org-acme",
      activeTeamID: "team-sales",
      isLoaded: true,
    });
    const feeds: Record<string, HomeFeed> = {
      "team-sales": questionFeed("Sales quotes"),
      "team-ops": questionFeed("Ops rota"),
    };
    const asked: (string | null)[] = [];
    server.use(
      getGetHomeFeedMockHandler200(async ({ request }) => {
        const team = request.headers.get("X-Team-Id");
        asked.push(team);
        if (team === "team-ops") await delay(300);
        return feeds[team ?? ""] ?? homeFeed();
      }),
    );
    render(<ScopedHome />, { queryClient: getQueryClient() });
    expect(await screen.findByText("Sales quotes?")).toBeDefined();

    act(() => {
      useOrgTeamStore.setState({ activeTeamID: "team-ops" });
    });

    // While the new team's feed is on its way, Home waits for it.
    await waitFor(() => expect(asked).toContain("team-ops"));
    expect(screen.queryByText("Couldn't load your tasks.")).toBeNull();
    expect(await screen.findByText("Ops rota?")).toBeDefined();
    await waitFor(() => expect(screen.queryByText("Sales quotes?")).toBeNull());
    expect(screen.queryByText(/answered (elsewhere|somewhere else)/i)).toBe(
      null,
    );
  });
});

describe("an approval whose card the feed left out", () => {
  test("is still sent, for the organization and team in view", async () => {
    useOrgTeamStore.setState({
      activeOrgID: "org-acme",
      activeTeamID: "team-sales",
      isLoaded: true,
    });
    const part = { ...emailPart("e1", "dana@example.com"), review: null };
    const card = approvalsCard(taskView("t-mail"), [part]);
    server.use(getGetHomeFeedMockHandler200(() => homeFeed({ cards: [card] })));
    const sent: { body: unknown; org: string | null; team: string | null }[] =
      [];
    server.use(
      http.post("*/api/review/action", async ({ request }) => {
        sent.push({
          body: await request.json(),
          org: request.headers.get("X-Org-Id"),
          team: request.headers.get("X-Team-Id"),
        });
        return HttpResponse.json({
          approved_count: 1,
          rejected_count: 0,
          failed_count: 0,
        });
      }),
    );
    render(<ScopedHome />);

    const approve = await screen.findByRole("button", { name: /^Approve/ });
    await userEvent.click(approve);

    await waitFor(() => expect(sent).toHaveLength(1));
    expect(sent[0]).toEqual({
      body: {
        reviews: [{ node_exec_id: part.review_id, approved: true }],
        surface: "home",
      },
      org: "org-acme",
      team: "team-sales",
    });
    expect(screen.queryByText(/Couldn.t send/i)).toBeNull();
  });
});
