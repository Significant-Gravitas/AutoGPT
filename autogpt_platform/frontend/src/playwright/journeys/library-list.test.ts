import { describe, expect, it } from "vitest";

import { idsInList } from "./library-list";

describe("idsInList", () => {
  it("reads the ids of a Library list, in order", () => {
    expect(idsInList({ agents: [{ id: "a" }, { id: "b" }] })).toEqual([
      "a",
      "b",
    ]);
  });

  it("reads an empty Library as no ids", () => {
    expect(idsInList({ agents: [] })).toEqual([]);
  });

  it.each([
    ["a workflow without an id", { agents: [{}] }],
    ["a workflow whose id isn't a string", { agents: [{ id: 7 }] }],
    ["a workflow with an empty id", { agents: [{ id: "a" }, { id: "" }] }],
    ["a null workflow", { agents: [null] }],
    ["agents that aren't a list", { agents: { id: "a" } }],
    ["no agents", {}],
    ["null", null],
    ["a string", "agents"],
  ])("refuses %s as malformed", (_, body) => {
    expect(idsInList(body)).toBeNull();
  });
});
