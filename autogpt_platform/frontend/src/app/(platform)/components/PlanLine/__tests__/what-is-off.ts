import { expect } from "vitest";

import { screen } from "@/tests/integrations/test-utils";

/** Every button that is off, by its name. Each has to say why, but for those in
 *  `anyway`, which the plan has no part in. `where` is the whole screen unless
 *  given, such as a drawer. */
export function whatIsOff(
  anyway: string[] = [],
  where: Pick<typeof screen, "queryAllByRole"> = screen,
) {
  return where
    .queryAllByRole<HTMLButtonElement>("button")
    .filter((button) => button.disabled)
    .filter((button) => !anyway.includes(nameOf(button)))
    .map((button) => {
      const name = nameOf(button);
      expect(
        button.closest('[data-testid="read-only-reason"]'),
        `why "${name}" is off`,
      ).not.toBeNull();
      return name;
    });
}

function nameOf(button: HTMLButtonElement) {
  return button.getAttribute("aria-label") ?? button.textContent ?? "";
}
