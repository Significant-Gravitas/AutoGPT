import { describe, expect, test } from "vitest";
import { approveLabel } from "../components/GroupedApprovals/helpers";
import { getStepWindow } from "../components/StepsPane/helpers";
import { stuckLongTask } from "../__fixtures__/edges";
import { tenEmails } from "../__fixtures__/cards";
import { busyDay, lotsWaiting, nextMorning } from "../__fixtures__/moments";
import { getHeading } from "../helpers";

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
