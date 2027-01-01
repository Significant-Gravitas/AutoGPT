import { describe, expect, test } from "vitest";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import {
  describeFolderMoveError,
  describeRefusedValue,
} from "./useArtifactsFolders";

describe("describeRefusedValue", () => {
  const refusal = (msg: unknown, status = 422) =>
    new ApiError("body -> name: ...", status, { detail: [{ msg }] });

  test("gives the server's words without Pydantic's prefix", () => {
    expect(describeRefusedValue(refusal("Value error, Name is taken"))).toBe(
      "Name is taken",
    );
    expect(describeRefusedValue(refusal("String is too long"))).toBe(
      "String is too long",
    );
  });

  test("says nothing of any other failure", () => {
    expect(describeRefusedValue(refusal("conflict", 409))).toBeUndefined();
    expect(describeRefusedValue(refusal(undefined))).toBeUndefined();
    expect(
      describeRefusedValue(new ApiError("bad", 422, null)),
    ).toBeUndefined();
    expect(describeRefusedValue(new Error("offline"))).toBeUndefined();
  });
});

describe("describeFolderMoveError", () => {
  test("names the folder on a clash at the destination", () => {
    expect(
      describeFolderMoveError(new ApiError("conflict", 409, null), "Q3"),
    ).toBe("A folder named “Q3” is already there");
  });

  test("explains a refused cycle", () => {
    expect(
      describeFolderMoveError(new ApiError("bad request", 400, null), "Q3"),
    ).toBe("A folder can't be moved into itself");
  });

  test("falls back for anything else, including a non-API failure", () => {
    expect(describeFolderMoveError(new ApiError("boom", 500, null), "Q3")).toBe(
      "Failed to move folder",
    );
    expect(describeFolderMoveError(new Error("offline"), "Q3")).toBe(
      "Failed to move folder",
    );
  });
});
