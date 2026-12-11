"use client";

import { useAuth } from "@/lib/auth/hooks/useAuth";
import {
  selectIsSessionUnknown,
  useAuthStore,
} from "@/lib/auth/hooks/useAuthStore";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import {
  type Org,
  type Team,
  useOrgTeamStore,
} from "@/services/org-team/store";
import { useEffect, useRef, useState } from "react";
import { useMemberTeams } from "./useMemberTeams";
import { useResetOnScopeSwitch } from "./useResetOnScopeSwitch";
import {
  chooseOrg,
  fetchMemberTeams,
  fetchOrgList,
  fetchPersonalOrg,
  forgetSavedScope,
  isUnscopedOrg,
  type Lookup,
  readSavedOrg,
  resetScopedQueries,
} from "./workspace-lookup";

interface PersonalScope {
  userID: string;
  org: Org;
  team: Team;
}

/**
 * Opens the signed-in user's workspace in the store, and empties it on
 * sign-out. Nothing waits for it: the page renders at once, requests sent
 * before it opens carry no organization (so the server answers from the
 * caller's personal workspace), and screens that list workspace data wait for
 * `isLoaded` themselves.
 *
 * Without organizations, the server's personal organization and its default
 * team, in one update; the saved choice is deleted unread. With them, the
 * saved organization if the server's list holds it, else the personal one.
 */
export function useOrgTeamProvider() {
  const { isLoggedIn, user, isUserLoading } = useAuth();
  const userID = user?.id ?? null;
  const {
    enabled: collaborationEnabled,
    ready: collaborationReady,
    answered: collaborationAnswered,
  } = useFlagStatus(Flag.SHOW_ORG_SETTINGS);
  const isSessionUnknown = useAuthStore(selectIsSessionUnknown);
  const activeOrgID = useOrgTeamStore((state) => state.activeOrgID);
  const activeTeamID = useOrgTeamStore((state) => state.activeTeamID);
  const [retry, setRetry] = useState(0);
  const lookupKey = `${userID}:${retry}`;
  // The lookup that failed, by user and retry: a later attempt starts clear.
  const [failedLookup, setFailedLookup] = useState<string | null>(null);
  const personalScope = useRef<PersonalScope | null>(null);
  // One lookup of the personal organization per user and retry, asked for as
  // soon as the user is known so it runs beside the flag request, not after.
  // With organizations on its answer goes unused: one spare request per cold
  // load, on purpose, so organizations off never waits for the flag first.
  const personalLookup = useRef<{
    key: string;
    answer: Promise<Lookup<Org>>;
  } | null>(null);

  function lookUpPersonalOrg(key: string) {
    if (personalLookup.current?.key !== key) {
      personalLookup.current = { key, answer: fetchPersonalOrg() };
    }
    return personalLookup.current.answer;
  }

  useEffect(() => {
    // While the session is still hydrating, isLoggedIn is transiently false:
    // clearing context then would wipe the query cache mid-flight.
    if (isUserLoading) return;
    if (!isLoggedIn || !userID) {
      personalScope.current = null;
      if (!isSessionUnknown) useOrgTeamStore.getState().clearContext();
      return;
    }
    // An unanswered flag is not a disabled cohort: nothing opens until it
    // answers or times out. The personal lookup starts meanwhile, for when
    // it answers off.
    if (!collaborationReady) {
      void lookUpPersonalOrg(lookupKey);
      return;
    }

    let cancelled = false;

    function failWorkspace(accountRefused: boolean) {
      personalScope.current = null;
      const store = useOrgTeamStore.getState();
      if (collaborationAnswered) store.clearContext();
      store.setLoaded(true);
      // A closed or banned account has no workspace: its own page (the
      // account-closed screen, or the sign-out) renders instead of the retry.
      if (!accountRefused) setFailedLookup(lookupKey);
    }

    async function openPersonalScope(signedInID: string) {
      const org = await lookUpPersonalOrg(lookupKey);
      if (cancelled) return;
      const teams = org.ok ? await fetchMemberTeams(org.value.id) : null;
      if (cancelled) return;
      const team = teams?.ok
        ? teams.value.find((member) => member.isDefault)
        : undefined;
      if (!org.ok || !team) {
        const failed = !org.ok ? org : teams && !teams.ok ? teams : null;
        failWorkspace(failed?.refused ?? false);
        return;
      }
      // A timed-out flag may yet answer on, so the saved choice is kept, but
      // for the next page load: this one stays in the personal scope it opens
      // here, since chooseOrg prefers the organization already open.
      if (collaborationAnswered) forgetSavedScope();
      personalScope.current = { userID: signedInID, org: org.value, team };
      useOrgTeamStore.getState().setPersonalScope(org.value, team);
      setFailedLookup(null);
    }

    async function openListedOrg() {
      const list = await fetchOrgList();
      if (cancelled) return;
      const store = useOrgTeamStore.getState();
      if (!list.ok || list.value.length === 0) {
        if (list.ok) store.setOrgs([]);
        store.setLoaded(true);
        return;
      }
      store.setOrgs(list.value);
      const current = store.activeOrgID;
      const target = chooseOrg(list.value, current, readSavedOrg());
      if (target === current) return;
      store.setActiveOrg(target);
      // What loaded before any workspace opened is the personal workspace's.
      if (current === null && !isUnscopedOrg(list.value, target)) {
        resetScopedQueries();
      }
    }

    if (collaborationEnabled) {
      void openListedOrg();
    } else {
      // Organizations just turned off with another workspace open (a shared
      // one, say): the API refuses anything but the personal scope now, so it
      // closes at once rather than once the personal lookup answers.
      const personal = personalScope.current;
      const openOrgID = useOrgTeamStore.getState().activeOrgID;
      const isOwnPersonal =
        personal?.userID === userID && personal.org.id === openOrgID;
      if (openOrgID !== null && !isOwnPersonal) {
        useOrgTeamStore.getState().dropScope();
      }
      void openPersonalScope(userID);
    }
    return () => {
      cancelled = true;
    };
  }, [
    isLoggedIn,
    userID,
    lookupKey,
    isUserLoading,
    isSessionUnknown,
    collaborationEnabled,
    collaborationReady,
    collaborationAnswered,
  ]);

  // A create or join callback started before the flag turned off can still
  // select an organization or team afterwards: put the personal scope back.
  useEffect(() => {
    const personal = personalScope.current;
    if (!collaborationReady || collaborationEnabled || isUserLoading) return;
    if (!isLoggedIn || !personal || personal.userID !== userID) return;
    if (activeOrgID === personal.org.id && activeTeamID === personal.team.id) {
      return;
    }
    if (collaborationAnswered) forgetSavedScope();
    useOrgTeamStore.getState().setPersonalScope(personal.org, personal.team);
  }, [
    collaborationReady,
    collaborationEnabled,
    collaborationAnswered,
    isUserLoading,
    isLoggedIn,
    userID,
    activeOrgID,
    activeTeamID,
  ]);

  useMemberTeams({
    enabled:
      collaborationReady &&
      collaborationEnabled &&
      isLoggedIn &&
      !isUserLoading,
  });
  useResetOnScopeSwitch();

  return {
    showWorkspaceError:
      failedLookup === lookupKey && isLoggedIn && !collaborationEnabled,
    retry: () => setRetry((value) => value + 1),
  };
}
