import { describe, expect, test } from "vitest";
import { heldReview } from "@/app/(platform)/copilot/components/ApprovalQueue/__tests__/fixtures";
import { resultLine, toCardView } from "../cardHelpers";
import {
  NOW,
  approvalsCard,
  askCard,
  emailPart,
  frankie,
  taskView,
} from "../__fixtures__/feeds";

describe("what the answers came to", () => {
  test("is said in the past form of what the actions did", () => {
    expect(
      resultLine({ verb: "created", sent: 7, not_sent: 2, failed: 1 }),
    ).toBe("7 created, 2 not created, 1 failed");
    expect(resultLine({ sent: 8, not_sent: 2 })).toBe("8 sent, 2 not sent");
  });
});

describe("what the answers came to so far", () => {
  test("is its own line on the card, not a fact", () => {
    const task = taskView("t", {
      result: { verb: "created", sent: 3, not_sent: 2 },
    });
    const card = toCardView(
      approvalsCard(task, [
        emailPart("a", "a@example.com"),
        emailPart("b", "b@example.com"),
      ]),
      NOW,
    );

    expect(card.progress).toBe("3 created, 2 not created");
    expect(card.facts ?? []).toEqual([]);
  });
});

describe("a group's shared facts", () => {
  test("sit in each part's meta line, not on the card", () => {
    const task = taskView("t");
    const card = toCardView(
      approvalsCard(task, [
        emailPart("a", "a@example.com"),
        emailPart("b", "b@example.com"),
      ]),
      NOW,
    );

    expect(card.facts ?? []).toEqual([]);
    for (const part of card.approvals!.parts) {
      expect(part.preview?.meta).toContain("Subject: Your framing quote");
    }
  });

  test("a single approval keeps its facts on the card", () => {
    const card = toCardView(
      approvalsCard(taskView("t"), [emailPart("a", "a@example.com")]),
      NOW,
    );

    expect(card.facts?.map((fact) => fact.label)).toContain("Subject");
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

describe("an approval the supervisor doubts", () => {
  function doubted(doubt: string, reason: string) {
    const review = heldReview({
      id: "s1",
      tool: "bash_exec",
      args: { command: "ls" },
      mode: "auto",
      reason,
      reasonKind: "supervisor",
      headline: { ask: "Run a command" },
      extra: { doubt },
    });
    const part = {
      review_id: review.node_exec_id,
      tool_call_id: "call-s1",
      tool: "bash_exec",
      headline: "Run a command",
      review,
      created_at: NOW,
    };
    const task = taskView("t", { expert: frankie });
    return toCardView(approvalsCard(task, [part]), NOW);
  }

  test("about scope, notes the Expert's own question and never says safe", () => {
    const card = doubted(
      "scope",
      "I found 12 more studios that fit. Want me to include them?",
    );

    expect(card.note).toBe(
      "I found 12 more studios that fit. Want me to include them?",
    );
  });

  test("about risk, says it is not sure this is safe in a plain sentence", () => {
    const card = doubted("risk", "this sends the list to your Slack");

    expect(card.note).toBe(
      "Not sure this is safe. This sends the list to your Slack.",
    );
  });
});
