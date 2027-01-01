import { expect, it } from "vitest";

import { GOOGLE_ACCESS_SCOPES } from "@/lib/google-access";

import { GOOGLE_PERMISSIONS } from "./google-parts";

// `googleAccessScopes.contract.test.ts` holds that list to our Google steps, so
// a permission one of them starts to ask for can't be without words here.
it("has words for every permission our Google steps ask for", () => {
  expect(Object.keys(GOOGLE_PERMISSIONS).sort()).toEqual(
    [...GOOGLE_ACCESS_SCOPES].sort(),
  );
});
