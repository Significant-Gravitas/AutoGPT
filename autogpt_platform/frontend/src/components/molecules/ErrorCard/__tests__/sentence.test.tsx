import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";

import { ErrorCard } from "../ErrorCard";

const WITH_MORE_TO_COME =
  "We had the following error when retrieving the charges:";

it("says what couldn't be loaded when it has nothing more to say", () => {
  render(<ErrorCard context="the charges" />);

  expect(screen.getByText("Couldn't load the charges.")).toBeDefined();
  expect(screen.queryByText(WITH_MORE_TO_COME)).toBeNull();
});

it.each([
  ["a detail", { responseError: { message: "The list is locked." } }],
  ["a hint", { hint: "The list is locked." }],
])("leads up to %s", (_what, more) => {
  render(<ErrorCard context="the charges" {...more} />);

  expect(screen.getByText(WITH_MORE_TO_COME)).toBeDefined();
  expect(screen.getByText("The list is locked.")).toBeDefined();
});
