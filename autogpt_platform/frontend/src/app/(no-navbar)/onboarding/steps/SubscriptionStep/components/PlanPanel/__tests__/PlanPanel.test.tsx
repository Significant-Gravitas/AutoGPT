import { getGetOnboardingDetectedToolsMockHandler200 } from "@/app/api/__generated__/endpoints/brain-dump/brain-dump.msw";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import type { DetectedToolsResponse } from "@/app/api/__generated__/models/detectedToolsResponse";
import type { DetectedToolView } from "@/app/api/__generated__/models/detectedToolView";
import type { PlanResponse } from "@/app/api/__generated__/models/planResponse";
import type { RecommendedExpert } from "@/app/api/__generated__/models/recommendedExpert";
import type { SuggestedTask } from "@/app/api/__generated__/models/suggestedTask";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { act, render, screen, within } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { useOnboardingWizardStore } from "../../../../../store";
import { PlanPanel } from "../PlanPanel";

const OTTO_AVATAR = "Otto, your personal Head of AI";

const MARIA: RecommendedExpert = {
  template_id: "tpl-maria",
  name: "Maria",
  role: "SEO & Content",
  avatar_url: null,
};
const MAX: RecommendedExpert = {
  template_id: "tpl-max",
  name: "Max",
  role: "Sales",
  job_title: "Account Executive",
  avatar_url: null,
};
const MINA: RecommendedExpert = {
  template_id: "tpl-mina",
  name: "Mina",
  role: "Chief of Staff",
  avatar_url: null,
};

const NEWSLETTER: SuggestedTask = {
  id: "t1",
  title: "Draft this week's newsletter",
  prompt: "Draft this week's newsletter",
  why: "Your list hasn't heard from you in a month.",
  expert_template_id: "tpl-maria",
};
const LEADS: SuggestedTask = {
  id: "t2",
  title: "Follow up with last week's leads",
  prompt: "Follow up with last week's leads",
  why: null,
  expert_template_id: "tpl-max",
};
const INVOICES: SuggestedTask = {
  id: "t3",
  title: "Sort the invoices inbox",
  prompt: "Sort the invoices inbox",
  why: "Three suppliers are waiting on you.",
  expert_template_id: null,
};
const LAUNCH: SuggestedTask = {
  id: "t4",
  title: "Plan the spring launch",
  prompt: "Plan the spring launch",
  expert_template_id: "tpl-mina",
};
const HIRING: SuggestedTask = {
  id: "t5",
  title: "Write the first job post",
  prompt: "Write the first job post",
  expert_template_id: "tpl-mina",
};

function makePlan(overrides: Partial<PlanResponse> = {}): PlanResponse {
  return {
    ready: true,
    source: "llm",
    skipped_dump: false,
    heard: "You run a bakery and lose your evenings to invoices.",
    team: [MARIA, MAX, MINA],
    tasks: [NEWSLETTER, LEADS, INVOICES],
    ...overrides,
  };
}

// The owner line is split across spans; match the element whose whole text
// is the line, not an ancestor that only contains it.
function hasText(text: string) {
  return function match(_content: string, element: Element | null) {
    if (element?.textContent !== text) return false;
    return Array.from(element.children).every(
      (child) => child.textContent !== text,
    );
  };
}

function getTaskCards() {
  const list = screen.getByRole("list", { name: "Your first tasks" });
  return within(list).getAllByRole("listitem");
}

// The server answers the flag on for the rollout and for an account an admin
// granted organizations alike.
function serveOrganizations(enabled: boolean) {
  return getGetFeatureFlagsMockHandler({
    flags: { [Flag.SHOW_ORG_SETTINGS]: enabled },
    configured: true,
  });
}

beforeEach(() => {
  useOnboardingWizardStore.getState().reset();
});

describe("PlanPanel header", () => {
  test("introduces Otto's plan with his avatar and a second-level heading", () => {
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    const panel = screen.getByTestId("plan-panel");
    expect(within(panel).getByText("Otto's plan")).toBeDefined();
    expect(
      within(panel).getAllByRole("img", { name: OTTO_AVATAR }).length,
    ).toBeGreaterThan(0);
    expect(
      screen.getByRole("heading", {
        level: 2,
        name: "Here's what your team does first",
      }),
    ).toBeDefined();
    expect(screen.queryByRole("heading", { level: 1 })).toBeNull();
  });

  test("makes the heading the page title when the plan stands alone", () => {
    render(<PlanPanel plan={makePlan()} moment="continue" standalone />);

    expect(
      screen.getByRole("heading", {
        level: 1,
        name: "Here's what your team does first",
      }),
    ).toBeDefined();
    expect(screen.queryByRole("heading", { level: 2 })).toBeNull();
  });
});

describe("PlanPanel heard card", () => {
  test("repeats what Otto heard for a plan built from the brain dump", () => {
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    expect(screen.getByText("What I heard")).toBeDefined();
    expect(
      screen.getByText("You run a bakery and lose your evenings to invoices."),
    ).toBeDefined();
    expect(screen.queryByText("Based on your role")).toBeNull();
  });

  test("speaks to the role for a skipped dump", () => {
    useOnboardingWizardStore.setState({ role: "Engineering" });

    render(
      <PlanPanel
        plan={makePlan({ source: "fallback", skipped_dump: true, heard: null })}
        moment="trial"
      />,
    );

    expect(screen.getByText("Based on your role")).toBeDefined();
    expect(
      screen.getByText(
        "Engineering. You skipped the questions about your work, so this is a first plan for an engineer. Tell me about your business once you're in and I'll sharpen it.",
      ),
    ).toBeDefined();
    expect(screen.queryByText("What I heard")).toBeNull();
  });

  test("uses the role's own label and noun", () => {
    useOnboardingWizardStore.setState({ role: "Founder/CEO" });

    render(
      <PlanPanel
        plan={makePlan({ source: "fallback", skipped_dump: true, heard: null })}
        moment="trial"
      />,
    );

    expect(
      screen.getByText(
        "Founder / CEO. You skipped the questions about your work, so this is a first plan for a founder. Tell me about your business once you're in and I'll sharpen it.",
      ),
    ).toBeDefined();
  });

  test("keeps the line role-free for Other", () => {
    useOnboardingWizardStore.setState({ role: "Other" });

    render(
      <PlanPanel
        plan={makePlan({ source: "fallback", skipped_dump: true, heard: null })}
        moment="trial"
      />,
    );

    expect(
      screen.getByText(
        "You skipped the questions about your work, so this is a first plan to get going. Tell me about your work once you're in and I'll sharpen it.",
      ),
    ).toBeDefined();
  });

  test("does not call a dump that was not skipped a skip", () => {
    useOnboardingWizardStore.setState({ role: "Operations" });

    render(
      <PlanPanel
        plan={makePlan({ source: "fallback", skipped_dump: false })}
        moment="trial"
      />,
    );

    expect(screen.getByText("Based on your role")).toBeDefined();
    expect(
      screen.getByText(
        "Operations. This is a first plan for an operations lead. Tell me about your business once you're in and I'll sharpen it.",
      ),
    ).toBeDefined();
    expect(
      screen.queryByText(/You skipped the questions about your work/),
    ).toBeNull();
  });

  test("never shows heard text on a role plan", () => {
    useOnboardingWizardStore.setState({ role: "Marketing" });

    render(
      <PlanPanel
        plan={makePlan({ source: "fallback", heard: "Leftover dump text." })}
        moment="trial"
      />,
    );

    expect(screen.getByText("Based on your role")).toBeDefined();
    expect(screen.queryByText("Leftover dump text.")).toBeNull();
    expect(screen.queryByText("What I heard")).toBeNull();
  });
});

describe("PlanPanel task cards", () => {
  test("shows the first three tasks, in order", () => {
    render(
      <PlanPanel
        plan={makePlan({
          tasks: [NEWSLETTER, LEADS, INVOICES, LAUNCH, HIRING],
        })}
        moment="trial"
      />,
    );

    const cards = getTaskCards();
    expect(cards).toHaveLength(3);
    expect(within(cards[0]).getByText(NEWSLETTER.title)).toBeDefined();
    expect(within(cards[1]).getByText(LEADS.title)).toBeDefined();
    expect(within(cards[2]).getByText(INVOICES.title)).toBeDefined();
    expect(screen.queryByText(LAUNCH.title)).toBeNull();
    expect(screen.queryByText(HIRING.title)).toBeNull();
  });

  test("shows fewer cards when the plan has fewer tasks", () => {
    render(<PlanPanel plan={makePlan({ tasks: [LEADS] })} moment="trial" />);

    const cards = getTaskCards();
    expect(cards).toHaveLength(1);
    expect(within(cards[0]).getByText(LEADS.title)).toBeDefined();
  });

  test("marks only the first card to start with", () => {
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    const cards = getTaskCards();
    expect(within(cards[0]).getByText("Start here")).toBeDefined();
    expect(within(cards[1]).queryByText("Start here")).toBeNull();
    expect(within(cards[2]).queryByText("Start here")).toBeNull();
  });

  test("gives each card its owner's face, title, reason and owner line", () => {
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    const [newsletter] = getTaskCards();
    expect(
      within(newsletter).getByRole("img", { name: "Maria, AI Expert" }),
    ).toBeDefined();
    expect(within(newsletter).getByText(NEWSLETTER.title)).toBeDefined();
    expect(within(newsletter).getByText(NEWSLETTER.why!)).toBeDefined();
    expect(
      within(newsletter).getByText(
        hasText("Maria, SEO Content Manager · joins your team"),
      ),
    ).toBeDefined();
  });

  test("leaves the reason out when the task has none", () => {
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    const leads = getTaskCards()[1];
    // Title and owner line only: no third line of text in between.
    expect(leads.textContent).toBe(
      `${LEADS.title}Max, Account Executive · joins your team`,
    );
  });

  test("shows a role with no display label as it is", () => {
    render(<PlanPanel plan={makePlan({ tasks: [LAUNCH] })} moment="trial" />);

    const [launch] = getTaskCards();
    expect(
      within(launch).getByText(
        hasText("Mina, Chief of Staff · joins your team"),
      ),
    ).toBeDefined();
  });

  test("gives Otto a task with no owner", () => {
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    const invoices = getTaskCards()[2];
    expect(within(invoices).getByText("Otto handles this one")).toBeDefined();
    expect(
      within(invoices).getByRole("img", { name: OTTO_AVATAR }),
    ).toBeDefined();
    expect(within(invoices).queryByText(/joins your team/)).toBeNull();
  });

  test("gives Otto a task whose owner is not on the team", () => {
    render(
      <PlanPanel
        plan={makePlan({ team: [MARIA], tasks: [NEWSLETTER, LEADS] })}
        moment="trial"
      />,
    );

    const leads = getTaskCards()[1];
    expect(within(leads).getByText("Otto handles this one")).toBeDefined();
    expect(within(leads).getByRole("img", { name: OTTO_AVATAR })).toBeDefined();
    expect(
      within(leads).queryByRole("img", { name: "Max, AI Expert" }),
    ).toBeNull();
  });

  test("offers nothing to click or focus", async () => {
    const user = userEvent.setup();
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    expect(screen.queryAllByRole("button")).toHaveLength(0);
    expect(screen.queryAllByRole("link")).toHaveLength(0);
    await user.tab();
    expect(document.activeElement).toBe(document.body);
  });

  test("shows read-only detected-tool badges only on tasks that reference those tools", async () => {
    server.use(
      getGetOnboardingDetectedToolsMockHandler200({
        ready: true,
        mail_provider: "google",
        tools: [
          {
            slug: "linear",
            display_name: "Linear",
            provider_id: "linear",
            confidence: "high",
            category: "pm",
          },
          {
            slug: "notion",
            display_name: "Notion",
            provider_id: "mcp_notion",
            confidence: "high",
            category: "docs",
          },
          {
            slug: "slack",
            display_name: "Slack",
            provider_id: "slack",
            confidence: "medium",
            category: "chat",
          },
          {
            slug: "unconnectable",
            display_name: "Stripe",
            provider_id: null,
            confidence: "high",
            category: "billing",
          },
        ],
      }),
    );

    const linearTask: SuggestedTask = {
      id: "t1",
      title: "Draft this week's Stripe newsletter",
      prompt: "Draft a newsletter covering Stripe payouts.",
      why: "No connectable tools mentioned here.",
      expert_template_id: "tpl-maria",
    };
    const slackNotionTask: SuggestedTask = {
      id: "t2",
      title: "Summarize Slack updates into Notion",
      prompt: "Pull key Slack threads and post a summary in Notion.",
      why: "Keeps your Notion wiki current.",
      expert_template_id: "tpl-max",
    };
    const triageTask: SuggestedTask = {
      id: "t3",
      title: "Triage new Linear bugs",
      prompt: "Check Linear for untriaged issues.",
      why: null,
      expert_template_id: "tpl-mina",
    };

    render(
      <PlanPanel
        plan={makePlan({ tasks: [linearTask, slackNotionTask, triageTask] })}
        moment="trial"
      />,
    );

    const cards = getTaskCards();
    // Second card matches Slack + Notion and gets the single connect caption.
    expect(await within(cards[1]).findByText("Notion")).toBeDefined();
    expect(within(cards[1]).getByText("Slack")).toBeDefined();
    expect(
      within(cards[1]).getByText("· Connects after trial starts"),
    ).toBeDefined();

    // First card mentions only unconnectable Stripe — no unrelated badges padded.
    expect(within(cards[0]).queryByText("Linear")).toBeNull();
    expect(within(cards[0]).queryByText("Notion")).toBeNull();
    expect(within(cards[0]).queryByText("Slack")).toBeNull();
    expect(within(cards[0]).queryByText("Stripe")).toBeNull();
    expect(
      within(cards[0]).queryByText("· Connects after trial starts"),
    ).toBeNull();

    // Third card matches Linear without repeating the connect caption.
    expect(within(cards[2]).getByText("Linear")).toBeDefined();
    expect(
      within(cards[2]).queryByText("· Connects after trial starts"),
    ).toBeNull();

    expect(screen.queryAllByRole("button")).toHaveLength(0);
    expect(screen.queryAllByRole("link")).toHaveLength(0);
  });

  test("says a plan shown on its own connects its tools later in setup, whatever step comes next", async () => {
    server.use(
      getGetOnboardingDetectedToolsMockHandler200({
        ready: true,
        mail_provider: "google",
        tools: [
          {
            slug: "slack",
            display_name: "Slack",
            provider_id: "slack",
            confidence: "high",
            category: "chat",
          },
        ],
      }),
    );
    const slackTask: SuggestedTask = {
      id: "t1",
      title: "Summarize Slack updates",
      prompt: "Pull key Slack threads into a summary.",
      why: null,
      expert_template_id: "tpl-max",
    };

    render(
      <PlanPanel
        plan={makePlan({ tasks: [slackTask] })}
        moment="continue"
        standalone
      />,
    );

    const [card] = getTaskCards();
    expect(await within(card).findByText("Slack")).toBeDefined();
    expect(within(card).getByText("· Connects later in setup")).toBeDefined();
    expect(within(card).queryByText(/next step|after trial/)).toBeNull();
  });

  test("labels a skipped tool-aware plan as based on role and tools", () => {
    useOnboardingWizardStore.setState({ role: "Founder/CEO" });
    render(
      <PlanPanel
        plan={makePlan({ source: "llm", skipped_dump: true, heard: null })}
        moment="trial"
      />,
    );

    expect(screen.getByText("Based on your role & tools")).toBeDefined();
    expect(
      screen.getByText(
        "Founder / CEO. You skipped the questions about your work, so this plan is built from your role and the tools you already use. Tell me about your business once you're in and I'll sharpen it.",
      ),
    ).toBeDefined();
  });
});

describe("PlanPanel badges for tools inbox discovery finds later", () => {
  const POLL_MS = 2_500;
  // Long enough for the requests in flight to answer, short of the next poll.
  const SETTLE_MS = 100;
  // How long the plan keeps checking on a discovery that has not answered.
  const MAX_WAIT_MS = 20_000;
  const LINEAR: DetectedToolView = {
    slug: "linear",
    display_name: "Linear",
    provider_id: "linear",
    confidence: "high",
    category: "pm",
  };
  const SCANNING: DetectedToolsResponse = {
    ready: false,
    mail_provider: null,
    tools: [],
  };
  const TRIAGE: SuggestedTask = {
    id: "t1",
    title: "Triage new Linear bugs",
    prompt: "Check Linear for untriaged issues.",
    why: null,
    expert_template_id: "tpl-mina",
  };

  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.clearAllTimers();
    vi.useRealTimers();
  });

  // Answers from `answer` at the time of each request; counts the requests.
  function serveDiscovery(answer: () => DetectedToolsResponse) {
    const requests = { count: 0 };
    server.use(
      getGetOnboardingDetectedToolsMockHandler200(() => {
        requests.count += 1;
        return answer();
      }),
    );
    return requests;
  }

  async function advance(ms: number) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(ms);
    });
  }

  test("checks again while discovery is running and badges what it finds", async () => {
    const scan = { landed: false };
    const requests = serveDiscovery(() =>
      scan.landed
        ? { ready: true, mail_provider: "google", tools: [LINEAR] }
        : SCANNING,
    );

    render(<PlanPanel plan={makePlan({ tasks: [TRIAGE] })} moment="trial" />);
    await advance(SETTLE_MS);

    expect(requests.count).toBe(1);
    expect(within(getTaskCards()[0]).queryByText("Linear")).toBeNull();

    await advance(POLL_MS + SETTLE_MS);
    expect(requests.count).toBe(2);
    expect(within(getTaskCards()[0]).queryByText("Linear")).toBeNull();

    scan.landed = true;
    await advance(POLL_MS + SETTLE_MS);

    expect(requests.count).toBe(3);
    expect(within(getTaskCards()[0]).getByText("Linear")).toBeDefined();

    // Discovery has answered, so nothing is asked again.
    await advance(POLL_MS * 4);
    expect(requests.count).toBe(3);
  });

  test("stops checking on a discovery that does not answer in time", async () => {
    const requests = serveDiscovery(() => SCANNING);

    render(<PlanPanel plan={makePlan({ tasks: [TRIAGE] })} moment="trial" />);
    await advance(MAX_WAIT_MS + POLL_MS);
    const checks = requests.count;

    expect(checks).toBeGreaterThan(1);
    expect(checks).toBeLessThanOrEqual(2 + MAX_WAIT_MS / POLL_MS);
    await advance(POLL_MS * 4);
    expect(requests.count).toBe(checks);
  });
});

describe("PlanPanel's word for the experts it hires", () => {
  function expectWording({
    heading,
    owner,
    consent,
  }: {
    heading: string;
    owner: string;
    consent: string;
  }) {
    expect(
      screen.getByRole("heading", { level: 2, name: heading }),
    ).toBeDefined();
    const [newsletter] = getTaskCards();
    expect(within(newsletter).getByText(hasText(owner))).toBeDefined();
    expect(screen.getByText(consent)).toBeDefined();
  }

  test("says your team while organizations are off", () => {
    server.use(serveOrganizations(false));
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    expectWording({
      heading: "Here's what your team does first",
      owner: "Maria, SEO Content Manager · joins your team",
      consent:
        "Maria, Max and Mina join your team when your trial starts. Nothing runs until you pick a task.",
    });
  });

  test("says your experts where organizations are on", async () => {
    server.use(serveOrganizations(true));
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    await screen.findByRole("heading", {
      name: "Here's what your experts do first",
    });
    expectWording({
      heading: "Here's what your experts do first",
      owner: "Maria, SEO Content Manager · joins as your expert",
      consent:
        "Maria, Max and Mina join as your experts when your trial starts. Nothing runs until you pick a task.",
    });
    expect(screen.queryByText(/your team/)).toBeNull();
  });
});

describe("PlanPanel consent line", () => {
  test("names every expert who joins when the trial starts", () => {
    render(<PlanPanel plan={makePlan()} moment="trial" />);

    expect(
      screen.getByText(
        "Maria, Max and Mina join your team when your trial starts. Nothing runs until you pick a task.",
      ),
    ).toBeDefined();
  });

  test("uses the singular for one expert", () => {
    render(<PlanPanel plan={makePlan({ team: [MARIA] })} moment="trial" />);

    expect(
      screen.getByText(
        "Maria joins your team when your trial starts. Nothing runs until you pick a task.",
      ),
    ).toBeDefined();
  });

  test("leaves the tasks with Otto when nobody joins", () => {
    render(
      <PlanPanel
        plan={makePlan({ team: [], tasks: [INVOICES] })}
        moment="trial"
      />,
    );

    expect(
      screen.getByText(
        "Otto takes these on for now. You can hire experts any time. Nothing runs until you pick a task.",
      ),
    ).toBeDefined();
  });

  test("names the moment the team joins", () => {
    const { unmount } = render(
      <PlanPanel plan={makePlan()} moment="subscribe" />,
    );
    expect(
      screen.getByText(
        "Maria, Max and Mina join your team when you subscribe. Nothing runs until you pick a task.",
      ),
    ).toBeDefined();
    unmount();

    render(<PlanPanel plan={makePlan()} moment="continue" />);
    expect(
      screen.getByText(
        "Maria, Max and Mina join your team when you continue. Nothing runs until you pick a task.",
      ),
    ).toBeDefined();
  });
});

describe("PlanPanel while the plan is being written", () => {
  test("shows skeletons and says Otto is writing", () => {
    render(<PlanPanel plan={null} moment="trial" />);

    const panel = screen.getByTestId("plan-panel");
    expect(within(panel).getByTestId("plan-panel-pending")).toBeDefined();
    expect(within(panel).getByRole("status").textContent).toBe(
      "Otto is writing your plan",
    );
    expect(
      screen.getByRole("heading", { name: "Here's what your team does first" }),
    ).toBeDefined();
    expect(screen.queryByRole("list", { name: "Your first tasks" })).toBeNull();
    expect(screen.queryByText(/Nothing runs until you pick a task/)).toBeNull();
  });

  test("drops the skeletons and announces the plan once it arrives", () => {
    const { rerender } = render(<PlanPanel plan={null} moment="trial" />);
    const status = screen.getByRole("status");

    rerender(<PlanPanel plan={makePlan()} moment="trial" />);

    expect(screen.queryByTestId("plan-panel-pending")).toBeNull();
    // The same live region, outside the busy skeleton, so the change is read.
    expect(screen.getByRole("status")).toBe(status);
    expect(status.textContent).toBe("Your plan is ready");
    expect(status.closest("[aria-busy]")).toBeNull();
  });

  test("shows no steps until the server has reported any", () => {
    render(<PlanPanel plan={null} moment="trial" />);

    expect(
      screen.queryByRole("list", { name: "Writing your plan" }),
    ).toBeNull();
  });

  test("starts with the tasks and the team both being worked out", () => {
    render(
      <PlanPanel
        plan={null}
        progress={{ tasks_written: false, team_chosen: false }}
        moment="trial"
      />,
    );

    expect(progressSteps()).toEqual([
      ["Turning what you told us into tasks", "In progress"],
      ["Finding experts who fit your work", "In progress"],
      ["Choosing who takes each task", "Pending"],
    ]);
  });

  test("ticks off each step the server reports done", () => {
    const { rerender } = render(
      <PlanPanel
        plan={null}
        progress={{ tasks_written: false, team_chosen: true }}
        moment="trial"
      />,
    );
    expect(progressSteps()).toEqual([
      ["Turning what you told us into tasks", "In progress"],
      ["Finding experts who fit your work", "Completed"],
      ["Choosing who takes each task", "Pending"],
    ]);

    rerender(
      <PlanPanel
        plan={null}
        progress={{ tasks_written: true, team_chosen: true }}
        moment="trial"
      />,
    );
    expect(progressSteps()).toEqual([
      ["Turning what you told us into tasks", "Completed"],
      ["Finding experts who fit your work", "Completed"],
      ["Choosing who takes each task", "In progress"],
    ]);
  });

  test("uses role-and-tools progress wording when waiting on a skipped dump plan", () => {
    render(
      <PlanPanel
        plan={null}
        skippedDump
        progress={{ tasks_written: false, team_chosen: true }}
        moment="trial"
      />,
    );

    expect(progressSteps()).toEqual([
      ["Tailoring tasks to your role and tools", "In progress"],
      ["Finding experts who fit your work", "Completed"],
      ["Choosing who takes each task", "Pending"],
    ]);
  });
});

// Each step's label and the state its mark reads out.
function progressSteps() {
  const list = screen.getByRole("list", { name: "Writing your plan" });
  return within(list)
    .getAllByRole("listitem")
    .map((item) => {
      const mark = item.querySelector(".sr-only")?.textContent ?? "";
      return [item.textContent?.replace(mark, "") ?? "", mark];
    });
}
