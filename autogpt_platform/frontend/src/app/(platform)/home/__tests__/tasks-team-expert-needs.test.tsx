import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { HomeTasksFeed } from "../components/HomeTasksFeed/HomeTasksFeed";
import { NOW, homeFeed } from "../components/HomeTasksFeed/__fixtures__/feeds";
import { fakeSuggestions } from "./renderTasksFeed";
import { serveFeeds } from "./taskFeed";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

// With tasks on, what a manager's team experts need sits in Needs you as
// on dev's Home, and seeing to one reads the tasks feed again so it goes.

const EXPERT = "*/api/orgs/org/workspaces/team/experts/maria";

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
});

afterEach(() => {
  vi.useRealTimers();
});

function need(
  action: HomeTeamExpertAction["action"],
  title: string,
): HomeAttentionItem {
  return {
    id: `team-${action}`,
    kind: action === "approve_more" ? "approval" : "paused",
    priority: "high",
    title,
    description: "What is wrong.",
    why_it_matters: "What it holds up.",
    expert: { id: "maria", name: "Maria", role: "Planning", avatar_url: null },
    primary_action: { label: "Open team", href: "/team" },
    team_expert: {
      action,
      organization_id: "org",
      team_id: "team",
      expert_id: "maria",
      routine_id: null,
      paused_by_a_person: false,
    },
  };
}

function answers(path: string) {
  const calls: Request[] = [];
  server.use(
    http.post(`${EXPERT}${path}`, ({ request }) => {
      calls.push(request);
      return HttpResponse.json({});
    }),
  );
  return calls;
}

test.each([
  ["resume", "Maria is paused", "Resume", "/resume", "Resumed"],
  [
    "approve_more",
    "Maria needs approval to spend more",
    "Approve more",
    "/spending/approve",
    "Approved",
  ],
] as const)(
  "%s on the tasks Home reads the feed again, and the row goes",
  async (action, title, label, path, done) => {
    const reads = serveFeeds(
      homeFeed({ attention: [need(action, title)] }),
      homeFeed(),
    );
    const calls = answers(path);
    render(
      <>
        <HomeTasksFeed
          suggestions={fakeSuggestions()}
          canStartIdeas
          onMessageExpert={() => undefined}
        />
        <Toaster />
      </>,
    );

    await userEvent.click(
      await screen.findByRole("button", { name: `${label}: ${title}` }),
    );

    await screen.findByText(done);
    expect(calls).toHaveLength(1);
    await waitFor(() => expect(reads.length).toBeGreaterThan(1));
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: `${label}: ${title}` }),
      ).toBeNull(),
    );
  },
);
