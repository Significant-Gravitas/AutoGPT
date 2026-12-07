import { describe, expect, test } from "vitest";
import { partsLine } from "../components/AskCard/helpers";
import { approveLabel } from "../components/GroupedApprovals/helpers";
import { getStepWindow } from "../components/StepsPane/helpers";
import {
  giveTaskButton,
  tellWhatToWorkOnButton,
} from "../components/TrialReceipt/helpers";
import { newResults, stuckLongTask } from "../__fixtures__/edges";
import { headline, quickBooks, refund, tenEmails } from "../__fixtures__/cards";
import { busyDay, lotsWaiting, nextMorning } from "../__fixtures__/moments";
import { getHeading } from "../helpers";
import type { HomeTaskCardView } from "../types";

describe("The heading over the cards", () => {
  test.each([
    [
      lotsWaiting,
      "5 things need you",
      "14 approvals in 5 cards. Nothing is blocked, so the oldest is first.",
    ],
    [
      busyDay,
      "3 things need you",
      "First is the one holding up the most work.",
    ],
    [nextMorning, "1 thing needs you", "Then you're clear."],
  ])("reads like the prototype", (view, title, line) => {
    expect(getHeading(view, view.cards)).toEqual({ title, line });
  });

  function skipping(...ids: string[]) {
    return (card: HomeTaskCardView) => ids.includes(card.id);
  }

  test("with the blocking card skipped, says skipped ones wait at the back", () => {
    const open = [refund, headline, quickBooks];

    expect(getHeading(busyDay, open, skipping(quickBooks.id)).line).toBe(
      "Skipped ones wait at the back.",
    );
  });

  test("with every card skipped, says they wait at the back", () => {
    const open = [quickBooks, refund, headline];

    expect(
      getHeading(busyDay, open, skipping(quickBooks.id, refund.id, headline.id))
        .line,
    ).toBe("You skipped them for now. They wait at the back.");
  });

  test("with the one need skipped behind a result, says it waits at the back", () => {
    const [result] = newResults.cards;
    const view = { ...busyDay, cards: [refund, result] };

    expect(getHeading(view, [result, refund], skipping(refund.id))).toEqual({
      title: "1 thing needs you",
      line: "You skipped it for now. It waits at the back.",
    });
  });

  test("with nothing blocked, a skip keeps the oldest first", () => {
    const [first, ...rest] = lotsWaiting.cards;

    expect(
      getHeading(lotsWaiting, [...rest, first], skipping(first.id)).line,
    ).toBe(
      "14 approvals in 5 cards. Nothing is blocked, so the oldest is first.",
    );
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
