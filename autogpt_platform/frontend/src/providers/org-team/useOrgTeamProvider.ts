"use client";

import { useAuth } from "@/lib/auth/hooks/useAuth";
import {
  selectIsSessionUnknown,
  useAuthStore,
} from "@/lib/auth/hooks/useAuthStore";
import { ImpersonationState } from "@/lib/impersonation";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import {
  resetQueriesForFirstOrganization,
  resetScopedQueries,
} from "@/services/org-team/scoped-queries";
import {
  type Org,
  type Team,
  useOrgTeamStore,
} from "@/services/org-team/store";
import { useEffect, useRef, useState } from "react";
import {
  forgetLastOrganization,
  keepUntilAnswered,
  type LastOrganization,
  readLastOrganization,
  readRememberedPlace,
} from "@/services/org-team/last-organization";
import { tellOfLostOrganization } from "./tell-of-lost-organization";
import { useLostOrganizationMessage } from "./useLostOrganizationMessage";
import { useMemberTeams } from "./useMemberTeams";
import { usePageChange } from "./usePageChange";
import { useResetOnScopeSwitch } from "./useResetOnScopeSwitch";
import {
  chooseOrg,
  fallbackOrgs,
  fetchOrgList,
  fetchPersonalWorkspace,
  forgetSavedScope,
  isUnscopedOrg,
  type Lookup,
  type PersonalWorkspace,
  readSavedOrg,
  sharePersonalWorkspace,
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
 * team, from its one answer and in one update; the saved choice is deleted
 * unread. With them, the saved organization if the server's list holds it,
 * else the one whose plan covers them (a company's member works there), else
 * the personal one.
 *
 * Only the server's own "off" closes an organization. While nobody has said,
 * one already open stays open; with none open the personal one opens, so the
 * app works through an outage of the flag service.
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
  const needsPersonalOrg = useOrgTeamStore(
    (state) => state.awaitingPersonalOrg || state.missesPersonalOrg,
  );
  const otherOrgOpen = useOrgTeamStore(isOtherOrgActive);
  const retry = useOrgTeamStore((state) => state.lookupRetries);
  const retryLookup = useOrgTeamStore((state) => state.retryLookup);
  const lookupKey = `${userID}:${retry}`;
  // The lookup that failed, by user and retry: a later attempt starts clear.
  const [failedLookup, setFailedLookup] = useState<string | null>(null);
  const personalScope = useRef<PersonalScope | null>(null);
  // Whose workspace the store holds.
  const openedFor = useRef<string | null>(null);
  // The page loaded signed in, as the person it still has, and no organization
  // has been open on it.
  const isUntouched = useRef(true);
  // The organization the server was asked about on this page, once.
  const askedAbout = useRef<string | null>(null);
  // One lookup of the personal workspace per user and retry, asked for as
  // soon as the user is known so it runs beside the flag request, not after.
  // With organizations on, only a device with nothing saved reads it, for the
  // organization whose plan covers them; organizations off never waits for
  // the flag first.
  const personalLookup = useRef<{
    key: string;
    answer: Promise<Lookup<PersonalWorkspace>>;
  } | null>(null);

  // The list of organizations, asked for beside the flags where a company was
  // open last. Nothing reads it until they say that organizations are on, and
  // then the lookup that ends with it drops it: a later one asks anew.
  const earlyList = useRef<{
    key: string;
    answer: ReturnType<typeof fetchOrgList>;
  } | null>(null);

  function lookUpPersonalWorkspace(key: string) {
    if (personalLookup.current?.key !== key) {
      const askedAt = Date.now();
      const lookup = { key, answer: fetchPersonalWorkspace() };
      personalLookup.current = lookup;
      // Where a lost organization gives way to: the user's own, as the
      // server names it, never one picked from the list. Recorded only while
      // this lookup is still the current one: signing out drops it, so an
      // answer still out from an earlier session is never recorded for the
      // next, even the same user's.
      void lookup.answer.then((workspace) => {
        if (workspace.ok && personalLookup.current === lookup) {
          useOrgTeamStore.getState().setPersonalOrgID(workspace.value.org.id);
          sharePersonalWorkspace(workspace.value.answer, askedAt);
        }
      });
    }
    return personalLookup.current.answer;
  }

  // `last`: the organization this browser had open, which isn't the person's
  // own nor in the list the server gave them.
  function tellIfLost(last: LastOrganization, wasOpen: boolean) {
    // Opening their own place forgot it. A page closed before the answer must
    // not lose it.
    keepUntilAnswered(last);
    if (askedAbout.current === last.id) return;
    askedAbout.current = last.id;
    const { sessionEpoch } = useAuthStore.getState();
    void tellOfLostOrganization({
      last,
      wasOpen,
      // Not after a sign-out, even if the same person is back.
      isStillWanted: () =>
        openedFor.current === userID &&
        useAuthStore.getState().sessionEpoch === sessionEpoch,
    });
  }

  useEffect(() => {
    if (activeOrgID !== null) isUntouched.current = false;
  }, [activeOrgID]);

  useEffect(() => {
    // While the session is still hydrating, isLoggedIn is transiently false:
    // clearing context then would wipe the query cache mid-flight.
    if (isUserLoading) return;
    if (!isLoggedIn || !userID) {
      isUntouched.current = false;
      personalScope.current = null;
      if (!isSessionUnknown) {
        // clearContext forgets the personal organization, so the next
        // sign-in asks for it afresh.
        personalLookup.current = null;
        earlyList.current = null;
        openedFor.current = null;
        askedAbout.current = null;
        useOrgTeamStore.getState().clearContext();
      }
      return;
    }
    // Another account took over this tab with no sign-out in between: what is
    // open was the last one's, so it closes before anything is asked.
    if (openedFor.current !== null && openedFor.current !== userID) {
      isUntouched.current = false;
      personalScope.current = null;
      personalLookup.current = null;
      earlyList.current = null;
      useOrgTeamStore.getState().dropScope();
      useOrgTeamStore.getState().clearContext();
    }
    openedFor.current = userID;
    // An unanswered flag is not a disabled cohort: nothing opens until it
    // answers or times out. The personal lookup starts meanwhile, for when
    // it answers off.
    if (!collaborationReady) {
      void lookUpPersonalWorkspace(lookupKey);
      const { personalOrgID } = useOrgTeamStore.getState();
      // While staff act as somebody else, this browser says nothing of where
      // that person was.
      const isForCompany =
        !ImpersonationState.get() &&
        readRememberedPlace(personalOrgID) === "company";
      if (isForCompany && earlyList.current?.key !== lookupKey) {
        earlyList.current = { key: lookupKey, answer: fetchOrgList() };
      }
      return;
    }

    let cancelled = false;

    function failWorkspace(accountRefused: boolean) {
      personalScope.current = null;
      const store = useOrgTeamStore.getState();
      const last = readLastOrganization();
      if (collaborationAnswered) store.clearContext();
      // They are asked about it once the workspace opens.
      if (last && !accountRefused) keepUntilAnswered(last);
      store.setLoaded(true);
      // A closed or banned account has no workspace: its own page (the
      // account-closed screen, or the sign-out) renders instead of the retry.
      if (!accountRefused) setFailedLookup(lookupKey);
    }

    async function openPersonalScope(signedInID: string, wasOpen: boolean) {
      const workspace = await lookUpPersonalWorkspace(lookupKey);
      if (cancelled) return;
      const team = workspace.ok ? workspace.value.defaultTeam : null;
      if (!workspace.ok || !team) {
        failWorkspace(!workspace.ok && workspace.refused);
        return;
      }
      const { org } = workspace.value;
      // A timed-out flag may yet answer on, so the saved choice is kept, but
      // for the next page load: this one stays in the personal scope it opens
      // here, since chooseOrg prefers the organization already open.
      const last = collaborationAnswered ? readLastOrganization() : null;
      if (collaborationAnswered) forgetSavedScope();
      personalScope.current = { userID: signedInID, org, team };
      useOrgTeamStore.getState().setPersonalScope(org, team);
      setFailedLookup(null);
      if (last?.id === org.id) forgetLastOrganization(org.id);
      else if (last) tellIfLost(last, wasOpen);
    }

    async function openListedOrg() {
      const early = earlyList.current;
      let list = early?.key === lookupKey ? await early.answer : null;
      if (cancelled) return;
      if (!list || !doesEarlyListStand(list)) list = await fetchOrgList();
      if (cancelled) return;
      earlyList.current = null;
      const store = useOrgTeamStore.getState();
      if (!list.ok || list.value.length === 0) {
        if (list.ok) store.setOrgs([]);
        store.setLoaded(true);
        return;
      }
      // Before anything opens: that keeps another one in its place.
      const last = readLastOrganization();
      const saved = readSavedOrg();
      store.setOrgs(list.value);
      const fallback = await fallbackOrgs(
        list.value,
        store.activeOrgID,
        saved,
        () => lookUpPersonalWorkspace(lookupKey),
      );
      if (cancelled) return;
      const current = useOrgTeamStore.getState().activeOrgID;
      const target = chooseOrg(
        list.value,
        current,
        saved,
        fallback.covering,
        fallback.personal,
      );
      const isFirst = isUntouched.current;
      if (target !== current) store.setActiveOrg(target);
      if (last && !list.value.some((org) => org.id === last.id)) {
        tellIfLost(last, last.id === current);
      }
      if (target === current) return;
      // What loaded before any workspace opened is the personal workspace's.
      if (current === null && !isUnscopedOrg(list.value, target)) {
        if (isFirst) resetQueriesForFirstOrganization();
        else resetScopedQueries();
      }
    }

    if (collaborationEnabled) {
      void openListedOrg();
    } else if (
      collaborationAnswered ||
      !isOtherOrgActive(useOrgTeamStore.getState())
    ) {
      earlyList.current = null;
      // Organizations just turned off with another workspace open (a shared
      // one, say): the API refuses anything but the personal scope now, so it
      // closes at once rather than once the personal lookup answers.
      const personal = personalScope.current;
      const openOrgID = useOrgTeamStore.getState().activeOrgID;
      const isOwnPersonal =
        personal?.userID === userID && personal.org.id === openOrgID;
      const isLeavingOrg = openOrgID !== null && !isOwnPersonal;
      if (isLeavingOrg) useOrgTeamStore.getState().dropScope();
      void openPersonalScope(userID, isLeavingOrg);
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
    if (!collaborationAnswered || collaborationEnabled || isUserLoading) return;
    if (!isLoggedIn || !personal || personal.userID !== userID) return;
    if (activeOrgID === personal.org.id && activeTeamID === personal.team.id) {
      return;
    }
    forgetSavedScope();
    useOrgTeamStore.getState().setPersonalScope(personal.org, personal.team);
  }, [
    collaborationEnabled,
    collaborationAnswered,
    isUserLoading,
    isLoggedIn,
    userID,
    activeOrgID,
    activeTeamID,
  ]);

  // A lost organization closed before the server had named the personal one
  // (a device that never needed to ask): its answer opens it. A menu can miss
  // it the same way, and its answer lists it there; a lookup under way serves
  // both, however often either asks. A lookup that failed, the start-up's
  // included, is asked once more rather than leaving the app waiting until a
  // reload; not one that refused the account itself
  // (closed or banned), which has no workspace to ask for. When that fails
  // too nothing is waited for any more, so the screens that need an
  // organization can say so and offer a retry.
  useEffect(() => {
    if (!needsPersonalOrg || !isLoggedIn || !userID) return;
    const answer = lookUpPersonalWorkspace(lookupKey);
    const lookup = personalLookup.current;
    void answer.then((workspace) => {
      if (workspace.ok || workspace.refused) return;
      if (personalLookup.current !== lookup) return;
      personalLookup.current = null;
      const secondAnswer = lookUpPersonalWorkspace(lookupKey);
      const secondLookup = personalLookup.current;
      void secondAnswer.then((second) => {
        if (second.ok || personalLookup.current !== secondLookup) return;
        useOrgTeamStore.getState().stopAwaitingPersonalOrg();
      });
    });
  }, [needsPersonalOrg, isLoggedIn, userID, lookupKey]);

  useMemberTeams({
    enabled:
      collaborationReady &&
      (collaborationEnabled || (!collaborationAnswered && otherOrgOpen)) &&
      isLoggedIn &&
      !isUserLoading,
  });
  useResetOnScopeSwitch();
  usePageChange();
  useLostOrganizationMessage();

  return {
    showWorkspaceError:
      failedLookup === lookupKey && isLoggedIn && !collaborationEnabled,
    retry: retryLookup,
  };
}

// Whether the list asked for before the flags came is the answer, or is asked
// for once more. The server lists only the personal organization while it can't
// read the flags itself: taking that would open it, and save it as the choice,
// in place of the company that was open last.
function doesEarlyListStand(list: Lookup<Org[]>) {
  if (!list.ok) return list.refused;
  const saved = readSavedOrg();
  return list.value.some(({ id }) => id === saved);
}

// An organization other than the caller's own personal one is active, such as
// one they just joined.
function isOtherOrgActive(state: {
  activeOrgID: string | null;
  personalOrgID: string | null;
}) {
  return (
    state.activeOrgID !== null && state.activeOrgID !== state.personalOrgID
  );
}
