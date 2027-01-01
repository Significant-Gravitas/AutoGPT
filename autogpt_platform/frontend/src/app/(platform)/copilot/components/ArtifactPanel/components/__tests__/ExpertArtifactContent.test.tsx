import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, it, onTestFinished, vi } from "vitest";
import type { ExpertArtifact } from "../../../../store";
import { CopilotChatActionsProvider } from "../../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { ExpertArtifactContent } from "../ExpertArtifactContent";

const orgs = vi.hoisted(() => ({ on: false }));
vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) =>
      orgs.on && flag === actual.Flag.SHOW_ORG_SETTINGS,
  };
});

const fetched = {
  enabled: false,
  record: {
    identity: "You ship the frontend.",
    boundaries: "You never touch the backend.",
    voice_preferences: "Crisp.",
    weekly_budget: 500,
    role: "Frontend Engineer",
    tagline: null,
    avatar_url: null,
    color: "",
  },
};
const roster: { data: Record<string, unknown>[] } = { data: [] };
vi.mock("@/services/experts/scoped-queries", () => ({
  useListExpertIdentities: (options: {
    query: { enabled?: boolean; select: (r: unknown) => unknown };
  }) => ({
    data:
      options.query.enabled === false
        ? undefined
        : options.query.select({ status: 200, data: roster.data }),
    isError: false,
    isFetching: false,
    isSuccess: true,
  }),
  useGetExpert: (
    _id: string,
    options: { query: { enabled: boolean; select: (r: unknown) => unknown } },
  ) => {
    fetched.enabled = options.query.enabled;
    return {
      data: options.query.enabled
        ? options.query.select({ status: 200, data: fetched.record })
        : undefined,
    };
  },
}));

function expert(overrides: Partial<ExpertArtifact> = {}): ExpertArtifact {
  return {
    id: null,
    kind: "raise",
    name: "Otto",
    role: "Inbox triage",
    color: "violet-300",
    tagline: "Sorts your morning inbox.",
    about: "You group the morning inbox.",
    boundaries: "You never send a reply yourself.",
    voicePreferences: "Plain sentences.",
    weeklyBudget: 2000,
    avatarUrl: null,
    applied: false,
    ...overrides,
  };
}

describe("ExpertArtifactContent", () => {
  it("lays out every detail the proposal carries", () => {
    render(<ExpertArtifactContent expert={expert()} />);

    expect(screen.getByText("Otto")).toBeDefined();
    expect(screen.getByText("Inbox triage")).toBeDefined();
    expect(screen.getByText("Sorts your morning inbox.")).toBeDefined();
    expect(screen.getByText(/nothing created yet/i)).toBeDefined();
    expect(screen.getByText("Raised from a charter")).toBeDefined();
    expect(screen.getByText("You group the morning inbox.")).toBeDefined();
    expect(screen.getByText("You never send a reply yourself.")).toBeDefined();
    expect(screen.getByText("Plain sentences.")).toBeDefined();
    expect(screen.getByText("2000 credits")).toBeDefined();
    expect(screen.getByText("violet-300")).toBeDefined();
    expect(screen.queryByRole("link")).toBeNull();
  });

  it("reads a default budget and the team status once applied", () => {
    render(
      <ExpertArtifactContent
        expert={expert({ id: "exp-1", applied: true, weeklyBudget: null })}
      />,
    );

    expect(screen.getByText("On the team")).toBeDefined();
    expect(screen.getByText("Default")).toBeDefined();
    expect(screen.getByText("exp-1")).toBeDefined();
    expect(screen.queryByRole("link")).toBeNull();
  });

  it("fills a saved applied card's missing charter from the expert record", () => {
    render(
      <ExpertArtifactContent
        expert={expert({
          id: "exp-1",
          applied: true,
          about: null,
          boundaries: null,
          voicePreferences: null,
          weeklyBudget: null,
        })}
      />,
    );

    expect(fetched.enabled).toBe(true);
    expect(screen.getByText("You ship the frontend.")).toBeDefined();
    expect(screen.getByText("You never touch the backend.")).toBeDefined();
    expect(screen.getByText("Crisp.")).toBeDefined();
    expect(screen.getByText("500 credits")).toBeDefined();
  });

  it("does not fetch when the charter is already there", () => {
    render(<ExpertArtifactContent expert={expert({ id: "exp-1" })} />);

    expect(fetched.enabled).toBe(false);
    expect(screen.getByText("You group the morning inbox.")).toBeDefined();
  });

  it("shows the job title, else the role's title, under the name", () => {
    const { rerender } = render(
      <ExpertArtifactContent
        expert={expert({
          role: "Market & Competitor Intelligence",
          jobTitle: "Lead Market Analyst",
        })}
      />,
    );
    expect(screen.getByText("Lead Market Analyst")).toBeDefined();

    rerender(
      <ExpertArtifactContent
        expert={expert({ role: "Market & Competitor Intelligence" })}
      />,
    );
    expect(screen.getByText("Market Research Analyst")).toBeDefined();
    expect(screen.queryByText("Market & Competitor Intelligence")).toBeNull();
  });

  it("follows the roster's job title for an expert on the team", () => {
    roster.data = [
      {
        id: "exp-1",
        name: "Ada",
        avatar_url: null,
        role: "Market & Competitor Intelligence",
        job_title: "Lead Market Analyst",
        is_archived: false,
      },
    ];

    render(
      <ExpertArtifactContent
        expert={expert({
          id: "exp-1",
          applied: true,
          role: "Market & Competitor Intelligence",
        })}
      />,
    );

    expect(screen.getByText("Lead Market Analyst")).toBeDefined();
    roster.data = [];
  });

  it("leaves the viewer's roster unread on a shared chat", () => {
    roster.data = [
      {
        id: "exp-1",
        name: "Ada",
        avatar_url: null,
        role: "Market & Competitor Intelligence",
        job_title: "Lead Market Analyst",
        is_archived: false,
      },
    ];

    render(
      <CopilotChatActionsProvider onSend={vi.fn()} chatSurface="share">
        <ExpertArtifactContent
          expert={expert({
            id: "exp-1",
            applied: true,
            role: "Market & Competitor Intelligence",
          })}
        />
      </CopilotChatActionsProvider>,
    );

    expect(screen.getByText("Market Research Analyst")).toBeDefined();
    expect(screen.queryByText("Lead Market Analyst")).toBeNull();
    roster.data = [];
  });

  it("calls an expert yours in your own chat, not in one shared with you", () => {
    orgs.on = true;
    onTestFinished(() => {
      orgs.on = false;
    });
    const hired = expert({ id: "exp-1", applied: true });
    const { unmount } = render(<ExpertArtifactContent expert={hired} />);
    expect(screen.getByText("One of your experts")).toBeDefined();
    unmount();

    render(
      <CopilotChatActionsProvider onSend={vi.fn()} chatSurface="share">
        <ExpertArtifactContent expert={hired} />
      </CopilotChatActionsProvider>,
    );
    expect(screen.getByText("On the team")).toBeDefined();
    expect(screen.queryByText(/your experts/)).toBeNull();
  });
});
