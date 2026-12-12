import type { TaskView } from "@/app/api/__generated__/models/taskView";
import {
  cleanup,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { afterEach, describe, expect, test, vi } from "vitest";
import {
  NOW,
  askCard,
  remy,
  taskView,
} from "../../../../home/components/HomeTasksFeed/__fixtures__/feeds";
import { toCardView } from "../../../../home/components/HomeTasksFeed/cardHelpers";
import { ResultCard } from "../../../../home/components/HomeTasks/components/ResultCard/ResultCard";
import type { HomeTaskCardHandlers } from "../../../../home/components/HomeTasks/handlerTypes";
import { ExpertTaskCard } from "../../ExpertTaskCard/ExpertTaskCard";
import { cardFacts } from "../cardFacts";

vi.mock(
  "framer-motion",
  async () =>
    (await import("../../ExpertTaskCard/__tests__/framerMotionMock"))
      .framerMotionMock,
);

afterEach(() => {
  cleanup();
});

const TITLE = "Social scheduling tools";
const FOUND = "Buffer is the best fit for a team of two.";
const REPORT = { id: "file-1", name: "social-scheduler-comparison.md" };

/** One finished task as the server sends it to Home and to the chat alike:
 *  its result and the lead the server picked for it (`result_lead`, from
 *  `card_copy.result_lead`: what was found, else the model's result line,
 *  else "I finished “…”."). */
function finished(
  result: TaskView["result"],
  lead: string,
  plain = false,
): TaskView {
  return taskView("t-tools", {
    title: TITLE,
    expert: remy,
    status: "DONE",
    live_status: "DONE",
    result,
    plain_result: plain,
    result_lead: lead,
  });
}

const CASES = [
  [
    "what was found",
    finished(
      {
        summary: "I compared five scheduling tools.",
        found: FOUND,
        points: ["Lowest cost at your size."],
        files: [REPORT],
      },
      FOUND,
    ),
  ],
  [
    "the model's result line only",
    finished(
      { summary: "Compared five tools at your size." },
      "Compared five tools at your size.",
    ),
  ],
  [
    "neither",
    finished(
      { summary: `Finished: ${REPORT.name}`, files: [REPORT] },
      `I finished “${TITLE}”.`,
      true,
    ),
  ],
] as const;

const HANDLERS: HomeTaskCardHandlers = {
  stateOf: () => ({ busyKey: null, error: null, unticked: [] }),
  setUnticked: vi.fn(),
  answerApprovals: vi.fn(),
  answerQuestion: vi.fn(),
  runAction: vi.fn(),
  answerNextStep: vi.fn(),
  openFile: vi.fn(),
  openInChat: vi.fn(),
  skip: vi.fn(),
};

function homeLead(task: TaskView) {
  // The feed asks a result card with the task's lead (`cards.py`).
  const card = toCardView(askCard("result", task, task.result_lead!), NOW);
  render(<ResultCard card={card} handlers={HANDLERS} />);
  const lead = screen.getByRole("heading", { level: 4 }).textContent;
  cleanup();
  return lead;
}

function chatLead(task: TaskView) {
  const facts = cardFacts(task, "done", null);
  render(
    <ExpertTaskCard
      title={task.title}
      expert={null}
      status="done"
      steps={facts.steps}
      result={facts.result}
    />,
  );
  const result = screen.getByTestId("expert-task-result");
  const lead = within(result).getByTestId("expert-task-result-lead");
  return lead.textContent;
}

describe("a finished task's lead is the same on Home and in the chat", () => {
  test.each(CASES)("%s", (_case, task) => {
    const home = homeLead(task);

    expect(home).toBe(task.result_lead);
    expect(chatLead(task)).toBe(home);
  });
});
