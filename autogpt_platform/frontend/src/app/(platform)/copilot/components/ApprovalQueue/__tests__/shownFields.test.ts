import { expect, test } from "vitest";
import { cardArguments, shownFieldKeys, toApprovalItem } from "../helpers";
import { heldReview } from "./fixtures";

const ADA = {
  key: "expert_id",
  entity: "expert",
  id: "exp-ada",
  name: "Ada",
  href: "/team/exp-ada",
};

function item(extra: Record<string, unknown>, references: object[] = []) {
  return toApprovalItem(
    heldReview({
      id: "a",
      tool: "schedule_routine",
      args: {
        title: "Monday digest",
        prompt: "Post the digest.",
        crons: ["0 8 * * 1"],
        expert_id: "exp-ada",
      },
      extra: { references, ...extra },
    }),
  );
}

test("a card shows the arguments the server says it shows, in its order", () => {
  expect(
    shownFieldKeys(item({ shown: ["crons", "expert_id"] }, [ADA])),
  ).toEqual(["crons", "expert_id"]);
});

test("an id the server lists is shown only through a reference with a name", () => {
  expect(shownFieldKeys(item({ shown: ["crons", "expert_id"] }))).toEqual([
    "crons",
  ]);
});

test("a row written before the allowlist keeps every argument it stored", () => {
  expect(shownFieldKeys(item({}, [ADA]))).toEqual([
    "title",
    "prompt",
    "crons",
    "expert_id",
  ]);
});

test("the late result's copy of a card carries what it shows", () => {
  const card = cardArguments({
    arguments: { prompt: "Use block:x", title: "Find people" },
    fields: [],
    clipped: [],
    shown: [],
  });
  expect(card.shown).toEqual([]);
  expect(cardArguments({ arguments: {} }).shown).toBeNull();
});
