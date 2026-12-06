import { describe, expect, test } from "vitest";
import { resultLine, toCardView } from "../cardHelpers";
import { NOW, askCard, frankie, taskView } from "../__fixtures__/feeds";

describe("what the answers came to", () => {
  test("is said in the past form of what the actions did", () => {
    expect(
      resultLine({ verb: "created", sent: 7, not_sent: 2, failed: 1 }),
    ).toBe("7 created, 2 not created, 1 failed");
    expect(resultLine({ sent: 8, not_sent: 2 })).toBe("8 sent, 2 not sent");
  });
});

describe("the right pane's note", () => {
  const steps = [
    { name: "Make the ten folders", state: "doing" as const },
    { name: "Tell you they are ready", state: "todo" as const },
  ];

  test("is left out when it only repeats a step", () => {
    const task = taskView("t", {
      expert: frankie,
      steps,
      standing: "Make the ten folders",
    });
    const card = toCardView(askCard("stuck", task, "I got stuck."), NOW);

    expect(card.work?.kind === "steps" && card.work.note).toBeFalsy();
  });

  test("stays when it adds something", () => {
    const task = taskView("t", {
      expert: frankie,
      steps,
      standing: "Six of ten made",
    });
    const card = toCardView(askCard("stuck", task, "I got stuck."), NOW);

    expect(card.work?.kind === "steps" && card.work.note).toBe(
      "Six of ten made",
    );
  });
});
