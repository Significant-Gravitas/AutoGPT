import userEvent from "@testing-library/user-event";
import { describe, expect, test, vi } from "vitest";
import { render, screen, within } from "@/tests/integrations/test-utils";
import { ExpertTaskCard } from "@/app/(platform)/copilot/components/ExpertTaskCard/ExpertTaskCard";
import type {
  ExpertTaskPerson,
  ExpertTaskStatus,
  ExpertTaskStep,
} from "@/app/(platform)/copilot/components/ExpertTaskCard/helpers";
import { StepChip } from "../components/HomeTasks/components/CardStepper/StepChip";
import { CardTag } from "../components/HomeTasks/components/CardTag/CardTag";
import { StepsPane } from "../components/HomeTasks/components/StepsPane/StepsPane";
import {
  linkedInPost,
  tenEmails,
} from "../components/HomeTasks/__fixtures__/cards";
import { newResults } from "../components/HomeTasks/__fixtures__/edges";
import {
  emptyView,
  frankie,
  jules,
  maria,
  max,
  otto,
} from "../components/HomeTasks/__fixtures__/people";
import { renderHomeTasks } from "../components/HomeTasks/__tests__/renderHomeTasks";
import { classHits } from "./colourRoles";

vi.mock(
  "framer-motion",
  async () =>
    (
      await import(
        "@/app/(platform)/copilot/components/ExpertTaskCard/__tests__/framerMotionMock"
      )
    ).framerMotionMock,
);

// The inventory of status marks on Home and the chat's task card, as
// docs/engineering/tasks-and-home.md lists it ("Status marks"). A hue is a
// small mark beside words, never a fill behind them:
// - needs you: a warning dot, size-1.5 in a line and size-2 on a face; the
//   team line's "Needs you" in the warning tone
// - a new result: an info dot, "New" in the secondary tone
// - working: an action dot, pulsing only while a turn works on it
// - done: the success tick
// - error: the error tone on what went wrong, never a fill or a panel
// - "Skipped" is a grey tag; no filled status pill anywhere

const HUE_FILL = /\bbg-(warning|info|action|success|error)\b/;

/** A round mark with a status hue and no words in it. */
function dotsIn(root: Element) {
  return [...root.querySelectorAll<HTMLElement>(".rounded-full")].filter(
    (element) =>
      HUE_FILL.test(element.className) && !element.textContent?.trim(),
  );
}

/** "bg-warning size-1.5", with " pulsing" when it pulses. */
function look(dot: HTMLElement) {
  const fill = dot.className.match(HUE_FILL)?.[0] ?? "no hue";
  const size = dot.className.match(/\bsize-[\d.]+\b/)?.[0] ?? "no size";
  const pulse = /\banimate-pulse\b/.test(dot.className) ? " pulsing" : "";
  return `${fill} ${size}${pulse}`;
}

function looksIn(root: Element) {
  return [...new Set(dotsIn(root).map(look))];
}

/** Every class that puts a hue behind words, tints a panel or uses brand. A
 *  hue fill is allowed only on a dot with no words in it, and the pale
 *  green only behind StepChip's tick. */
function colourBreaks(root: Element) {
  return [root, ...root.querySelectorAll("*")].flatMap((element) => {
    const classes = element.getAttribute("class") ?? "";
    const hasWords = Boolean(element.textContent?.trim());
    return classHits(classes)
      .filter((hit) => {
        if (hit.rule === "brand or accent class") return true;
        if (hit.rule === "tinted surface") {
          return hasWords || hit.match !== "success-surface";
        }
        return hasWords;
      })
      .map((hit) => `${hit.rule}: ${hit.match} on "${element.textContent}"`);
  });
}

function teamMember(name: RegExp) {
  return within(screen.getByRole("region", { name: "Your team" })).getByRole(
    "button",
    { name },
  );
}

describe("status marks on Home", () => {
  test("the team row: needs you is a warning dot on the face and a warning line", () => {
    renderHomeTasks(
      emptyView({
        cards: [tenEmails, ...newResults.cards],
        team: [
          { expert: max, state: "needs_you", count: 1 },
          { expert: maria, state: "new_result", count: 1 },
          { expert: frankie, state: "working" },
          { expert: otto, state: "ready" },
        ],
      }),
    );

    const needs = teamMember(/^Max, /);
    expect(looksIn(needs)).toEqual(["bg-warning size-2"]);
    expect(within(needs).getByText(/^Needs you/).className).toContain(
      "text-warning-foreground",
    );

    const fresh = teamMember(/^Maria, /);
    expect(looksIn(fresh)).toEqual(["bg-info size-2"]);
    expect(within(fresh).getByText("New result").className).toContain(
      "text-foreground-secondary",
    );

    expect(looksIn(teamMember(/^Frankie, /))).toEqual([
      "bg-action size-2 pulsing",
    ]);
    expect(looksIn(teamMember(/^Otto, /))).toEqual([]);
  });

  test("a new result is an info dot in a line and a grey New", () => {
    renderHomeTasks(newResults);

    const ready = screen.getByRole("region", { name: "Ready for you" });
    const [first] = within(ready).getAllByRole("article");
    expect(looksIn(first)).toEqual(["bg-info size-1.5"]);
    const word = within(first).getByText("New");
    expect(word.className).toContain("text-foreground-secondary");
    expect(word.closest(".rounded-pill")).toBeNull();
  });

  test("a step waiting on the person is a warning dot in a line, read as waiting", () => {
    renderHomeTasks(emptyView({ cards: [linkedInPost] }));

    const step = screen
      .getByText("Waiting for your OK on the first one")
      .closest("li")!;
    expect(looksIn(step)).toEqual(["bg-warning size-1.5"]);
    expect(step.querySelector("svg")).toBeNull();
    expect(step.textContent).toContain("Waiting on you");
  });

  test("the step in progress is a still action dot, done the success tick", () => {
    render(
      <StepsPane
        title="Max's to-do list"
        steps={[
          { name: "Find the studios", state: "done" },
          { name: "Find a contact at each", state: "doing" },
        ]}
      />,
    );

    const doing = screen.getByText("Find a contact at each").closest("li")!;
    expect(looksIn(doing)).toEqual(["bg-action size-1.5"]);
    const done = screen.getByText("Find the studios").closest("li")!;
    expect(done.querySelector("svg")?.getAttribute("class")).toContain(
      "text-success",
    );
  });

  test("a done chip on the stepper is the success tick behind no words", () => {
    render(<StepChip label="Send emails" name="Send emails, done" isDone />);

    const chip = screen.getByRole("button", { name: "Send emails, done" });
    const tick = chip.querySelector("svg")!;
    expect(tick.getAttribute("class")).toContain("text-success");
    expect(tick.parentElement?.className).toContain("bg-success-surface");
    expect(tick.parentElement?.textContent).toBe("");
  });

  test("Skipped is a grey tag", () => {
    render(<CardTag>Skipped</CardTag>);

    const word = screen.getByText("Skipped");
    expect(word.className).toContain("text-foreground-secondary");
    expect(word.parentElement?.className).toContain("bg-surface-hover");
    expect(colourBreaks(document.body)).toEqual([]);
  });

  test("no hue fill behind words, tinted panel or brand on Home or a teammate's sheet", async () => {
    const user = userEvent.setup();
    renderHomeTasks(
      emptyView({
        cards: [linkedInPost, tenEmails, ...newResults.cards],
        team: [
          { expert: jules, state: "needs_you", count: 1 },
          { expert: maria, state: "new_result", count: 1 },
          { expert: frankie, state: "working" },
          { expert: otto, state: "ready" },
        ],
      }),
    );
    expect(colourBreaks(document.body)).toEqual([]);

    await user.click(teamMember(/^Jules, /));
    await screen.findByRole("dialog", { name: "Jules" });
    expect(colourBreaks(document.body)).toEqual([]);
  });
});

const MAX: ExpertTaskPerson = {
  id: "max",
  name: "Max",
  role: "Account Executive",
  avatarUrl: null,
};

const STEPS: ExpertTaskStep[] = [
  { name: "Pick the studios", state: "done" },
  { name: "Find the right person at each", state: "doing" },
  { name: "Draft an intro email for each", state: "todo" },
];

function renderCard(
  status: ExpertTaskStatus,
  props: Partial<Parameters<typeof ExpertTaskCard>[0]> = {},
) {
  return render(
    <ExpertTaskCard
      title="Outreach list of game studios"
      expert={MAX}
      status={status}
      steps={STEPS}
      currentLine="Finding the right person at each studio"
      defaultStepsOpen
      {...props}
    />,
  );
}

function card() {
  return screen.getByTestId("expert-task-card");
}

describe("status marks on the chat's task card", () => {
  test("working while a turn runs: every mark is an action dot in a line, pulsing", () => {
    renderCard("working", { isLive: true });

    expect(looksIn(card())).toEqual(["bg-action size-1.5 pulsing"]);
    expect(looksIn(screen.getByTestId("expert-task-line"))).toEqual([
      "bg-action size-1.5 pulsing",
    ]);
  });

  test("working between turns: the action dots hold still", () => {
    renderCard("working", { isLive: false });

    expect(looksIn(card())).toEqual(["bg-action size-1.5"]);
  });

  test("needs you: the status and the live line are warning dots in a line", () => {
    renderCard("needs_you", { currentLine: "Waiting on your OK" });

    expect(looksIn(screen.getByTestId("expert-task-status"))).toEqual([
      "bg-warning size-1.5",
    ]);
    expect(looksIn(screen.getByTestId("expert-task-line"))).toEqual([
      "bg-warning size-1.5",
    ]);
    expect(looksIn(card())).not.toContain("bg-info size-1.5");
  });

  test("done: the success tick and a grey word", () => {
    renderCard("done", {
      steps: STEPS.map((step) => ({ ...step, state: "done" as const })),
      currentLine: null,
    });

    const mark = screen.getByTestId("expert-task-status");
    expect(mark.querySelector("svg")?.getAttribute("class")).toContain(
      "text-success",
    );
    expect(within(mark).getByText("Done").className).toContain(
      "text-foreground-secondary",
    );
    expect(looksIn(card())).toEqual([]);
  });

  test.each(["scheduled", "stuck", "cancelled"] as const)(
    "%s: a light grey dot in a line and a grey word",
    (status) => {
      renderCard(status, { currentLine: null });

      const mark = screen.getByTestId("expert-task-status");
      const dot = mark.querySelector(".rounded-full")!;
      expect(dot.className).toContain("bg-fill-subtle");
      expect(dot.className).toContain("size-1.5");
    },
  );

  test("stuck: the error tone is on what went wrong, with no panel", () => {
    renderCard("stuck", {
      steps: [
        { name: "Pick the studios", state: "done" },
        { name: "Open the studio list", state: "failed" },
      ],
      currentLine: null,
      stuckReason: "The studio list would not open.",
      onRetry: vi.fn(),
    });

    const red = [...card().querySelectorAll(".text-error")];
    expect(red.length).toBeGreaterThan(0);
    for (const element of red) {
      const isIcon = element.tagName.toLowerCase() === "svg";
      expect(
        isIcon || element.textContent === "The studio list would not open.",
      ).toBe(true);
    }
  });

  test.each([
    "working",
    "needs_you",
    "done",
    "scheduled",
    "stuck",
    "cancelled",
  ] as const)(
    "%s: no hue fill behind words, tinted panel or brand",
    (status) => {
      renderCard(status, {
        stuckReason: "The studio list would not open.",
        cancelReason: "cancelled",
        nextRun: "Mon, 8:00 AM",
        onRetry: vi.fn(),
      });

      expect(colourBreaks(card())).toEqual([]);
    },
  );
});
