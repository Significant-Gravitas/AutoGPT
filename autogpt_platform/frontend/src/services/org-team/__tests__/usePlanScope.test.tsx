import { renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { ACME, PERSONAL } from "@/tests/integrations/org-plan-status";
import { useOrgTeamStore } from "../store";
import { usePlanScope } from "../usePlanScope";

const SIGNED_IN = { user: { id: "user-1" } as User, isUserLoading: false };
const SIGNING_IN = { user: null, isUserLoading: true };
const SIGNED_OUT = { user: null, isUserLoading: false };
const LOADED = { orgs: [PERSONAL, ACME], isLoaded: true };
const FAILED = { orgs: [], isLoaded: true };
const LOADING = { orgs: [], isLoaded: false };

afterEach(() => {
  useAuthStore.setState(SIGNED_OUT);
  useOrgTeamStore.setState({
    activeOrgID: null,
    orgs: [],
    isLoaded: false,
    awaitingPersonalOrg: false,
  });
});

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
    [
      "organizations that failed to load",
      SIGNED_IN,
      FAILED,
      null,
      undefined,
      "unknown",
    ],
    [
      "the personal one still being named",
      SIGNED_IN,
      { ...FAILED, awaitingPersonalOrg: true },
      null,
      undefined,
      "pending",
    ],
    ["signed out", SIGNED_OUT, LOADING, null, undefined, "personal"],
  ])("%s", (_name, signIn, orgs, activeOrgID, organization, expected) => {
    useAuthStore.setState(signIn);
    useOrgTeamStore.setState({ ...orgs, activeOrgID });

    const { result } = renderHook(() => usePlanScope(organization));

    expect(result.current).toBe(expected);
  });
});
