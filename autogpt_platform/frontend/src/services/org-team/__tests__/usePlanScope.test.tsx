import { renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { useOrgTeamStore } from "../store";
import { usePlanScope } from "../usePlanScope";

const auth = vi.hoisted(() => ({
  current: { isLoggedIn: true, isUserLoading: false },
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({ useAuth: () => auth.current }));

const SIGNED_IN = { isLoggedIn: true, isUserLoading: false };
const SIGNING_IN = { isLoggedIn: false, isUserLoading: true };
const SIGNED_OUT = { isLoggedIn: false, isUserLoading: false };
const LOADED = { orgs: [PERSONAL, ACME], isLoaded: true };
const LOADING = { orgs: [], isLoaded: false };

afterEach(() =>
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false }),
);

describe("usePlanScope", () => {
  it.each([
    ["a team organization", SIGNED_IN, LOADED, ACME.id, undefined, "team"],
    ["a personal one", SIGNED_IN, LOADED, PERSONAL.id, undefined, "personal"],
    [
      "a team's chat, from personal",
      SIGNED_IN,
      LOADED,
      PERSONAL.id,
      ACME.id,
      "team",
    ],
    [
      "organizations loading",
      SIGNED_IN,
      LOADING,
      ACME.id,
      undefined,
      "pending",
    ],
    [
      "a chat, organizations loading",
      SIGNED_IN,
      LOADING,
      null,
      ACME.id,
      "pending",
    ],
    ["sign-in loading", SIGNING_IN, LOADING, null, undefined, "pending"],
    ["signed out", SIGNED_OUT, LOADING, null, undefined, "personal"],
  ])("%s", (_name, signIn, orgs, activeOrgID, organization, expected) => {
    auth.current = signIn;
    useOrgTeamStore.setState({ ...orgs, activeOrgID });

    const { result } = renderHook(() => usePlanScope(organization));

    expect(result.current).toBe(expected);
  });
});
