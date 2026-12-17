import { describe, expect, test } from "vitest";
import { partsLine } from "../components/AskCard/helpers";
import { approveLabel } from "../components/GroupedApprovals/helpers";
import { getStepWindow } from "../components/StepsPane/helpers";
import {
  giveTaskButton,
  tellWhatToWorkOnButton,
} from "../components/TrialReceipt/helpers";
import {
  newResults,
  scheduledOnly,
  stuckLongTask,
} from "../__fixtures__/edges";
import { headline, quickBooks, refund, tenEmails } from "../__fixtures__/cards";
import { firstVisit } from "../__fixtures__/moments";
import { emptyView } from "../__fixtures__/people";
import { getHeading } from "../heading";
import type { HomeTaskCardView, HomeTasksView } from "../types";

describe("The heading sums up the page", () => {
  const quiet = emptyView();

  function heading(
    view: HomeTasksView,
    parts: Partial<Parameters<typeof getHeading>[1]> = {},
  ) {
    return getHeading(view, {
      decisions: [],
      results: 0,
      inMotion: 0,
      ...parts,
    });
  }

  test.each([
    [
      [refund],
      2,
      3,
      "One decision is waiting",
      "Two results are ready and three tasks are in motion.",
    ],
    [
      [refund, headline],
      0,
      1,
      "Two decisions are waiting",
      "One task is in motion.",
    ],
    [
      [refund, headline, quickBooks],
      1,
      0,
      "Three decisions are waiting",
      "One result is ready.",
    ],
    [[refund], 0, 0, "One decision is waiting", "Nothing else needs you."],
    [[], 2, 0, "Two results are ready", "Nothing needs you."],
    [
      [],
      1,
      3,
      "One result is ready",
      "Three tasks are in motion and nothing needs you.",
    ],
    [
      [],
      0,
      1,
      "One task is in motion",
      "Nothing needs you yet. It'll show here when something does.",
    ],
    [
      [],
      0,
      11,
      "11 tasks are in motion",
      "Nothing needs you yet. It'll show here when something does.",
    ],
  ])(
    "with %j asks, %i results and %i in motion",
    (decisions, results, inMotion, title, line) => {
      expect(heading(quiet, { decisions, results, inMotion })).toEqual({
        title,
        line,
      });
    },
  );

  test("counts in words from one to ten, digits after", () => {
    expect(heading(quiet, { inMotion: 10 }).title).toBe(
      "Ten tasks are in motion",
    );
    expect(heading(quiet, { results: 12 }).title).toBe("12 results are ready");
  });

  test("the old Home's rows count as things that need you", () => {
    expect(heading(emptyView({ attentionCount: 1 }))).toEqual({
      title: "One thing needs you",
      line: "Nothing else needs you.",
    });
    expect(
      heading(emptyView({ attentionCount: 2 }), { decisions: [refund] }).title,
    ).toBe("Three things need you");
  });

  test("never says You're clear while anything is in motion", () => {
    expect(heading(scheduledOnly, { inMotion: 1 }).title).toBe(
      "One task is in motion",
    );
    expect(heading(newResults, { inMotion: 1 }).title).not.toBe("You're clear");
  });

  test("with only repeats, says nothing needs you and they run on their own", () => {
    expect(heading(scheduledOnly)).toEqual({
      title: "Nothing needs you",
      line: "One task runs on its own.",
    });
    const two = {
      ...scheduledOnly,
      scheduled: [
        ...scheduledOnly.scheduled,
        { ...scheduledOnly.scheduled[0], id: "a2" },
      ],
    };
    expect(heading(two).line).toBe("Two tasks run on their own.");
  });

  test("You're clear only when nothing needs you, nothing is new and nothing moves", () => {
    expect(heading(quiet)).toEqual({
      title: "You're clear",
      line: "Nothing needs you. Give the team a task whenever you're ready.",
    });
  });

  function skipping(...ids: string[]) {
    return (card: HomeTaskCardView) => ids.includes(card.id);
  }

  test("with every decision skipped, says where they went", () => {
    expect(
      heading(quiet, {
        decisions: [refund, headline],
        results: 1,
        isSkipped: skipping(refund.id, headline.id),
      }).line,
    ).toBe("You skipped them for now. They wait at the back.");
    expect(
      heading(quiet, { decisions: [refund], isSkipped: skipping(refund.id) })
        .line,
    ).toBe("You skipped it for now. It waits at the back.");
  });

  test("with some decisions skipped, sums up the rest as usual", () => {
    expect(
      heading(quiet, {
        decisions: [refund, headline],
        results: 1,
        isSkipped: skipping(refund.id),
      }).line,
    ).toBe("One result is ready.");
  });

  test("the first visit keeps Your team is ready", () => {
    expect(heading(firstVisit).title).toBe("Your team is ready");
  });
});

describe("The approve label", () => {
  test.each([
    [10, "Send all 10"],
    [8, "Send 8 of 10"],
    [1, "Send 1 of 10"],
    [0, "None ticked"],
  ])("with %i ticked reads %s", (ticked, label) => {
    expect(approveLabel(tenEmails.approvals!, ticked)).toBe(label);
  });

  test("takes the verb from the group", () => {
    const group = { ...tenEmails.approvals!, verb: "Publish" };
    expect(approveLabel(group, 3)).toBe("Publish 3 of 10");
  });
});

describe("A group's parts by name", () => {
  const groupOf = (count: number) => ({
    ...tenEmails.approvals!,
    parts: tenEmails.approvals!.parts.slice(0, count),
  });

  test.each([
    [2, "Priya Nair and Tom Becker"],
    [4, "Priya Nair, Tom Becker, Aiko Tanaka and Marcus Reed"],
    [5, "Priya Nair, Tom Becker, Aiko Tanaka and 2 more"],
    [10, "Priya Nair, Tom Becker, Aiko Tanaka and 7 more"],
  ])("with %i parts reads %s", (count, line) => {
    const group = groupOf(count);
    const all = group.parts.map((part) => part.id);
    expect(partsLine(group, all)).toBe(line);
  });

  test("leaves out the parts the person unticked", () => {
    const group = groupOf(10);
    const ticked = group.parts
      .filter((part) => part.title !== "Tom Becker")
      .map((part) => part.id);
    expect(partsLine(group, ticked)).toBe(
      "Priya Nair, Aiko Tanaka, Marcus Reed and 6 more",
    );
    expect(partsLine(group, [])).toBe("");
  });
});

describe("A long to-do list", () => {
  test("shows the step that stopped with a few around it", () => {
    const steps =
      stuckLongTask.work?.kind === "steps" ? stuckLongTask.work.steps : [];
    const view = getStepWindow(steps);

    expect(view.steps).toHaveLength(8);
    expect(view.steps.some((step) => step.state === "failed")).toBe(true);
    expect(view.doneBefore).toBe(292);
    expect(view.after).toBe(0);
  });
});

describe("The trial's buttons that name an Expert", () => {
  test("name a one-word name as it is", () => {
    expect(giveTaskButton("Max")).toEqual({
      label: "Give Max this task",
      ariaLabel: undefined,
    });
    expect(tellWhatToWorkOnButton("Otto")).toEqual({
      label: "Tell Otto what to work on",
      ariaLabel: undefined,
    });
  });

  test("show a long name by its first word, and say it whole after the words on screen", () => {
    expect(giveTaskButton("Maximiliana Alexandrova-Featherstonehaugh")).toEqual(
      {
        label: "Give Maximiliana this task",
        ariaLabel:
          "Give Maximiliana this task, Maximiliana Alexandrova-Featherstonehaugh",
      },
    );
    expect(tellWhatToWorkOnButton("Otto  Pilot ")).toEqual({
      label: "Tell Otto what to work on",
      ariaLabel: "Tell Otto what to work on, Otto Pilot",
    });
  });
});
