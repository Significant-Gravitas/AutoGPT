import { describe, expect, it } from "vitest";
import { isDeploymentSkewError } from "../deployment-reload";

describe("isDeploymentSkewError", () => {
  it.each([
    Object.assign(new Error("Server Action was not found"), {
      name: "UnrecognizedActionError",
    }),
    Object.assign(new Error("Loading chunk 123 failed."), {
      name: "ChunkLoadError",
    }),
    new TypeError(`can't access property "call", e[d] is undefined`),
    new TypeError("Cannot read properties of undefined (reading 'call')"),
    new TypeError("undefined is not an object (evaluating 'e[d].call')"),
  ])("recognises %s", (error) => {
    expect(isDeploymentSkewError(error)).toBe(true);
  });

  it.each([
    new TypeError("Network error"),
    new TypeError("Failed to fetch"),
    new Error(`can't access property "call", e[d] is undefined`),
    `can't access property "call", e[d] is undefined`,
    null,
  ])("does not treat %s as a new deployment", (error) => {
    expect(isDeploymentSkewError(error)).toBe(false);
  });
});
