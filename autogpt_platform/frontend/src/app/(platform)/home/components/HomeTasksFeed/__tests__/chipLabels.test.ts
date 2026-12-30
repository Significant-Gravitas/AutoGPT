import { describe, expect, test } from "vitest";
import { toCardView } from "../cardHelpers";
import { withDistinctLabels } from "../chipLabels";
import { NOW, askCard, frankie, taskView } from "../__fixtures__/feeds";

function signIn(index: number) {
  const task = taskView(`t-${index}`, {
    title: `Export ledger ${index}`,
    expert: frankie,
  });
  return toCardView(askCard("setup", task, "Can you connect it?"), NOW);
}

describe("the stepper's tags", () => {
  test("count repeats in plain English ordinals", () => {
    const cards = withDistinctLabels(
      Array.from({ length: 23 }, (_, index) => signIn(index + 1)),
    );
    const labels = cards.map((card) => card.label);

    expect(labels[0]).toBe("Frankie's sign-in");
    expect(labels[1]).toBe("Frankie's 2nd sign-in");
    expect(labels[2]).toBe("Frankie's 3rd sign-in");
    expect(labels[3]).toBe("Frankie's 4th sign-in");
    expect(labels[10]).toBe("Frankie's 11th sign-in");
    expect(labels[11]).toBe("Frankie's 12th sign-in");
    expect(labels[12]).toBe("Frankie's 13th sign-in");
    expect(labels[20]).toBe("Frankie's 21st sign-in");
    expect(labels[22]).toBe("Frankie's 23rd sign-in");
    expect(new Set(labels).size).toBe(labels.length);
  });

  test("a repeated tag with no owner gives way to the task's title", () => {
    const [first, second] = withDistinctLabels([
      { ...signIn(1), label: "10 folders" },
      { ...signIn(2), label: "10 folders" },
    ]);

    expect(first.label).toBe("10 folders");
    expect(second.label).toBe("Export ledger 2");
  });
});
