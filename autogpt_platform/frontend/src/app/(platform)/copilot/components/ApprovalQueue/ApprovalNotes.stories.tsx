import type { Meta, StoryObj } from "@storybook/nextjs";
import { http, HttpResponse } from "msw";
import { userEvent, within } from "storybook/test";
import type { Expert } from "@/app/api/__generated__/models/expert";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { NeedsYou } from "@/app/(platform)/home/components/NeedsYou/NeedsYou";
import {
  ada,
  homeHeldItem,
  makeDashboard,
} from "@/app/(platform)/home/__tests__/heldItems";
import { RunDetailCard } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/selected-views/RunDetailCard/RunDetailCard";
import { ExpertNeedsYouSection } from "@/app/(platform)/team/[expertId]/components/ExpertNeedsYouSection/ExpertNeedsYouSection";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { FloatingReviewsPanel } from "@/components/organisms/FloatingReviewsPanel/FloatingReviewsPanel";
import { PendingReviewsList } from "@/components/organisms/PendingReviewsList/PendingReviewsList";
import { ChatMessagesContainer } from "../ChatMessagesContainer/ChatMessagesContainer";
import { CopilotChatActionsProvider } from "../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { CHAT_SESSION, folder, heldReview } from "./__tests__/fixtures";

// Every place a person answers one proposal, each with its note field.
const meta: Meta = {
  title: "Copilot/ApprovalNotes",
  parameters: { layout: "fullscreen" },
  decorators: [
    (Story) => (
      <TooltipProvider>
        <Story />
      </TooltipProvider>
    ),
  ],
};

export default meta;
type Story = StoryObj;

// An MCP write as run_capability raises it when the chat's gate is off.
const mcpReview: PendingHumanReviewModel = {
  node_exec_id: "copilot-node-mcp-mcp.linear.app:ab12",
  node_id: "copilot-node-mcp-mcp.linear.app",
  user_id: "u-1",
  session_id: CHAT_SESSION,
  graph_exec_id: null,
  graph_id: null,
  graph_version: null,
  payload: {
    server_url: "https://mcp.linear.app/mcp",
    tool: "create_issue",
    arguments: { title: "Fix the login page", team: "Web" },
  },
  instructions:
    "Run MCP tool 'create_issue' on mcp.linear.app with the shown arguments? This endpoint requires approval for writes.",
  editable: true,
  status: "WAITING",
  created_at: new Date(),
};

const runReview: PendingHumanReviewModel = {
  ...mcpReview,
  node_exec_id: "ne-1",
  node_id: "n-1",
  session_id: null,
  graph_exec_id: "run-1",
  graph_id: "g-1",
  graph_version: 1,
  payload: { to: "dana@acme.com", subject: "Your renewal" },
  instructions: "Check the email before it goes out",
  agent_name: "Invoice follow-up",
};

function waiting(reviews: PendingHumanReviewModel[]) {
  return {
    msw: {
      handlers: [
        http.get(`*/api/review/session/${CHAT_SESSION}/answered`, () =>
          HttpResponse.json([]),
        ),
        http.get(`*/api/review/session/${CHAT_SESSION}`, () =>
          HttpResponse.json(reviews),
        ),
        http.get("*/api/review/execution/*", () => HttpResponse.json(reviews)),
        http.get("*/api/graphs/*/executions/*", () =>
          HttpResponse.json({ id: "run-1", status: "REVIEW" }),
        ),
      ],
    },
  };
}

const frankie = {
  id: "frankie",
  name: "Frankie",
  avatarUrl: null,
  role: "Engineer",
  isArchived: false,
  readOnlyReason: null,
};

interface ChatProps {
  expert?: typeof frankie;
  // What the person's answer put in the chat.
  said?: string;
}

function Chat({ expert, said }: ChatProps) {
  return (
    <CopilotChatActionsProvider
      onSend={() => undefined}
      onBackendTurn={() => undefined}
      assistantName={expert?.name ?? "Otto"}
    >
      <div className="flex h-[48rem] flex-col">
        <ChatMessagesContainer
          status="ready"
          error={undefined}
          isLoading={false}
          sessionID={CHAT_SESSION}
          expertIdentity={expert}
          messages={[
            {
              id: "asked",
              role: "user",
              parts: [{ type: "text", text: "File a bug for the login page." }],
            },
            {
              id: "made",
              role: "assistant",
              parts: [
                {
                  type: "text",
                  text: "Filing it in Linear needs your approval.",
                },
              ],
            },
            ...(said
              ? [
                  {
                    id: "said",
                    role: "user" as const,
                    parts: [{ type: "text" as const, text: said }],
                  },
                ]
              : []),
          ]}
        />
      </div>
    </CopilotChatActionsProvider>
  );
}

export const YellowCardInTheChat: Story = {
  render: () => <Chat />,
  parameters: waiting([mcpReview]),
};

export const YellowCardInAnExpertsChat: Story = {
  render: () => <Chat expert={frankie} />,
  parameters: waiting([{ ...mcpReview, expert_name: "Frankie" }]),
};

export const YellowCardNoteInTheChat: Story = {
  render: () => <Chat said="Rejected: Put it in the Mobile team instead" />,
  parameters: waiting([]),
};

export const WorkflowStepCard: Story = {
  render: () => <Chat />,
  parameters: waiting([
    heldReview({
      id: "step",
      tool: "workflow_step",
      headline: { ask: "Run", object: "Gmail Send" },
    }),
  ]),
};

export const ReviewAllDialog: Story = {
  render: () => <Chat />,
  parameters: waiting([folder("a", "Q3 reports", 6), folder("b", "Invoices")]),
  play: async ({ canvasElement }) => {
    await userEvent.click(
      await within(canvasElement).findByRole(
        "button",
        { name: "Review all" },
        { timeout: 10_000 },
      ),
    );
  },
};

const homeItems = [
  homeHeldItem(folder("f1", "Q3 reports"), { expert: ada }),
  homeHeldItem(folder("f2", "Invoices"), { expert: null }),
];

export const HomeNeedsYou: Story = {
  render: () => (
    <div className="mx-auto max-w-[56rem] p-6">
      <NeedsYou dashboard={makeDashboard(homeItems)} />
    </div>
  ),
};

export const HomeReviewDialog: Story = {
  render: () => <NeedsYou dashboard={makeDashboard(homeItems)} />,
  play: async ({ canvasElement }) => {
    await userEvent.click(
      await within(canvasElement).findByRole("button", {
        name: "Create library folder Q3 reports",
      }),
    );
  },
};

export const ExpertPage: Story = {
  render: () => (
    <div className="mx-auto max-w-[48rem] p-6">
      <ExpertNeedsYouSection expert={{ id: ada.id } as Expert} />
    </div>
  ),
  parameters: {
    msw: {
      handlers: [
        http.get("*/api/home*", () =>
          HttpResponse.json(makeDashboard(homeItems)),
        ),
      ],
    },
  },
};

// What a run's Reviews tab draws.
export const WorkflowRunPage: Story = {
  render: () => (
    <div className="mx-auto max-w-[56rem] p-6">
      <RunDetailCard>
        <PendingReviewsList reviews={[runReview]} />
      </RunDetailCard>
    </div>
  ),
};

export const BuilderPanel: Story = {
  render: () => (
    <div className="h-[44rem]">
      <FloatingReviewsPanel executionId="run-1" graphId="g-1" />
    </div>
  ),
  parameters: waiting([runReview]),
  play: async ({ canvasElement }) => {
    await userEvent.click(
      await within(canvasElement).findByRole(
        "button",
        { name: "1 Review Pending" },
        { timeout: 10_000 },
      ),
    );
  },
};
