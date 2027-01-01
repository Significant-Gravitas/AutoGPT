import { MarketplaceAgentBlock } from "@/app/(platform)/build/components/NewControlPanel/NewBlockMenu/MarketplaceAgentBlock";
import { AgentListCard } from "@/app/(platform)/copilot/components/ToolChain/AgentCards";
import { pauseBody } from "@/app/(platform)/copilot/components/TurnPausedCard/helpers";
import { ExpertCard } from "@/app/(platform)/marketplace/components/ExpertsSection/components/ExpertCard";
import { FeaturedAgentCard } from "@/app/(platform)/marketplace/components/FeaturedAgentCard/FeaturedAgentCard";
import { StoreCard } from "@/app/(platform)/marketplace/components/StoreCard/StoreCard";
import { WorkflowTile } from "@/app/(platform)/marketplace/components/WorkflowsShelf/components/WorkflowTile";
import { AgentTableCard } from "@/app/(platform)/profile/(user)/dashboard/components/AgentTableCard/AgentTableCard";
import { MobileSubmissionItem } from "@/app/(platform)/settings/creator-dashboard/components/MobileSubmissionItem/MobileSubmissionItem";
import { TourPlanCard } from "@/app/(public)/tour/chat/components/TourPlanCard/TourPlanCard";
import type { ExpertTemplate } from "@/app/api/__generated__/models/expertTemplate";
import type { StoreAgent } from "@/app/api/__generated__/models/storeAgent";
import type { StoreSubmission } from "@/app/api/__generated__/models/storeSubmission";
import { SubmissionStatus } from "@/app/api/__generated__/models/submissionStatus";
import { render } from "@/tests/integrations/test-utils";
import type { ReactElement } from "react";
import { describe, expect, it } from "vitest";

function agent(runs: number): StoreAgent {
  return {
    slug: "digest",
    agent_name: "Digest",
    agent_image: "",
    creator: "ada",
    creator_avatar: "",
    sub_heading: "",
    description: "Sums up your week",
    runs,
    rating: 0,
    agent_graph_id: "",
  };
}

function submission(run_count: number): StoreSubmission {
  return {
    listing_id: "listing-1",
    user_id: "user-1",
    slug: "digest",
    graph_id: "graph-1",
    graph_version: 1,
    listing_version_id: "version-1",
    listing_version: 1,
    name: "Digest",
    sub_heading: "",
    description: "Sums up your week",
    instructions: null,
    categories: [],
    image_urls: [],
    video_url: null,
    agent_output_demo_url: null,
    submitted_at: null,
    changes_summary: null,
    status: SubmissionStatus.APPROVED,
    run_count,
  };
}

// The card names three skills and counts the rest.
function expert(uncounted: number): ExpertTemplate {
  return {
    id: "maria",
    name: "Maria",
    avatar_url: null,
    role: "Marketing",
    tagline: "Writes your posts.",
    bio: null,
    skills: [],
    categories: ["marketing"],
    identity: "You are Maria.",
    voice_preferences: "Direct.",
    boundaries: "Ask first.",
    protected_soul_rules: [],
    is_template: true,
    source_template_id: null,
    is_archived: false,
    workflows: [],
    bundled_skills: Array.from({ length: 3 + uncounted }, (_, index) => ({
      id: `skill-${index}`,
      slug: `skill-${index}`,
      title: `Skill ${index}`,
      description: "",
    })),
  };
}

function plan(steps: number) {
  return {
    goal: "A weekly digest",
    steps: Array.from({ length: steps }, (_, index) => ({
      description: `Do part ${index}`,
      blockName: "Block",
    })),
  };
}

function pausedAfter(steps: number) {
  return pauseBody({
    name: "Otto",
    pause: {
      reason: "steps",
      resets_at: null,
      steps,
      checkpoint_saved: true,
      started: true,
    },
  });
}

function storeCard(runs: number) {
  return (
    <StoreCard
      agentName="Digest"
      agentImage=""
      description="Sums up your week"
      runs={runs}
      rating={0}
      onClick={() => {}}
      avatarSrc=""
    />
  );
}

// [where, the card for a count, what it says for none, for one and for 1,234]
const CARDS: [string, (count: number) => ReactElement, string[]][] = [
  ["marketplace card", storeCard, ["No runs", "1 run", "1,234 runs"]],
  [
    "featured marketplace card",
    (runs) => (
      <FeaturedAgentCard agent={agent(runs)} backgroundColor="bg-violet-50" />
    ),
    ["No runs", "1 run", "1,234 runs"],
  ],
  [
    "marketplace workflow tile",
    (runs) => <WorkflowTile agent={agent(runs)} />,
    ["No runs", "1 run", "1,234 runs"],
  ],
  [
    "marketplace workflow in the builder's menu",
    (runs) => (
      <MarketplaceAgentBlock
        title="Digest"
        slug="digest"
        loading={false}
        number_of_runs={runs}
      />
    ),
    ["0 runs", "1 run", "1,234 runs"],
  ],
  [
    "workflow found in a chat",
    (runs) => (
      <AgentListCard agents={[{ id: "ada/digest", name: "D", runs }]} />
    ),
    ["0 runs", "1 run", "1,234 runs"],
  ],
  [
    "creator dashboard card",
    (runs) => (
      <AgentTableCard
        storeAgentSubmission={submission(runs)}
        onViewSubmission={() => {}}
      />
    ),
    ["0 runs", "1 run", "1,234 runs"],
  ],
  [
    "creator dashboard row on a phone",
    (runs) => (
      <MobileSubmissionItem
        submission={submission(runs)}
        onView={() => {}}
        onEdit={() => {}}
        onDelete={async () => {}}
      />
    ),
    ["0 runs", "1 run", "1.2K runs"],
  ],
  [
    "chat paused after a long run",
    (steps) => <p>{pausedAfter(steps)}</p>,
    ["taken 0 steps on", "taken 1 step on", "taken 1,234 steps on"],
  ],
];

describe("a count and its noun", () => {
  it.each(CARDS)("agree on a %s", (_, card, [none, one, many]) => {
    for (const [count, text] of [
      [0, none],
      [1, one],
      [1234, many],
    ] as const) {
      const { container, unmount } = render(card(count));
      expect(container.textContent).toMatch(new RegExp(`${text}(?!s)`));
      unmount();
    }
  });

  it("agree on an expert's card, which counts only the skills it doesn't name", () => {
    for (const [uncounted, text] of [
      [1, "+1 skill"],
      [2, "+2 skills"],
    ] as const) {
      const { getByText, unmount } = render(
        <ExpertCard expert={expert(uncounted)} isHired={false} />,
      );
      expect(getByText(text)).toBeDefined();
      unmount();
    }
    const { queryByText } = render(
      <ExpertCard expert={expert(0)} isHired={false} />,
    );
    expect(queryByText(/^\+\d/)).toBeNull();
  });

  it("agree on the tour's plan, in its title and in its text", () => {
    for (const [steps, text] of [
      [1, "1 step"],
      [3, "3 steps"],
    ] as const) {
      const { getByText, unmount } = render(
        <TourPlanCard plan={plan(steps)} />,
      );
      expect(getByText(`Build Plan — ${text}`)).toBeDefined();
      expect(getByText(`Here's the plan (${text}):`)).toBeDefined();
      unmount();
    }
  });
});
