"use client";

import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import { useEffect, useRef, useState } from "react";

import type { EarlierDay } from "../../earlierDays";
import { shareFailureNeedsTeams } from "../../helpers";
import { closePutBack, sayPutBack } from "./sayPutBack";
import { type Terms, useShareRequests } from "./useShareRequests";

interface Args {
  orgId: string;
  graphId: string;
  refresh: () => Promise<void>;
  refreshTeams: () => void;
}

/** One send's own record of what the team had: a token, compared by identity
 *  and not by its version, which two sends can share. */
interface BeforeSend {
  version: number;
}

export interface Failure {
  teamId: string;
  action: "share" | "change" | "stop";
  /** The share a change was asked of, as it was then. */
  before?: GrantResponse;
}

/** Everything the box does, by team. Whether it worked or not, the list is
 *  asked for again: an answer that got lost may still have changed it. */
export function useShareActions({
  orgId,
  graphId,
  refresh,
  refreshTeams,
}: Args) {
  const { put, remove, listed } = useShareRequests(orgId, graphId);
  const [justSharedIds, setJustSharedIds] = useState<string[]>([]);
  /** The version each team had before it was sent the changes. Kept from the
   *  moment of asking, as the answer can get lost: `sentFrom` compares it with
   *  what the list says the team has. */
  const [beforeSend, setBeforeSend] = useState<Record<string, BeforeSend>>({});
  const [stopped, setStopped] = useState<GrantResponse[]>([]);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [busyTeamId, setBusyTeamId] = useState<string | null>(null);

  // What was just done is said until the box closes, and not after it.
  const isClosed = useRef(false);
  useEffect(() => {
    isClosed.current = false;
    return () => {
      isClosed.current = true;
      closePutBack();
    };
  }, []);

  /** Whether it was seen to work. If not, the list was read again by then. */
  async function act(attempt: Failure, send: () => Promise<unknown>) {
    let hasWorked = true;
    closePutBack();
    setFailure(null);
    setBusyTeamId(attempt.teamId);
    try {
      await send();
    } catch (error: unknown) {
      hasWorked = false;
      setFailure(attempt);
      if (shareFailureNeedsTeams(error)) refreshTeams();
    }
    setBusyTeamId(null);
    const refreshed = refresh();
    if (!hasWorked) await refreshed;
    return hasWorked;
  }

  function change(grant: GrantResponse, send: () => Promise<unknown>) {
    return act(
      { teamId: grant.principal_id, action: "change", before: grant },
      send,
    );
  }

  function forgetChangesSent(teamId: string) {
    setBeforeSend(({ [teamId]: _, ...others }) => others);
  }

  function forgetNotes(teamId: string) {
    setJustSharedIds((ids) => ids.filter((id) => id !== teamId));
    forgetChangesSent(teamId);
  }

  /** The version Undo gives back, once the team has another one. */
  function sentFrom(grant: GrantResponse): number | null {
    const before = beforeSend[grant.principal_id];
    if (!before || grant.follow_latest) return null;
    return before.version === grant.agent_graph_version ? null : before.version;
  }

  async function share(teamId: string, terms: Omit<Terms, "version">) {
    const hasWorked = await act({ teamId, action: "share" }, () =>
      put(teamId, { ...terms, version: null }),
    );
    if (hasWorked) setJustSharedIds((ids) => [...ids, teamId]);
    return hasWorked;
  }

  function changeLevel(grant: GrantResponse, capability: string) {
    return change(grant, () =>
      put(grant.principal_id, { ...termsOf(grant), capability }),
    );
  }

  async function changeKept(grant: GrantResponse, getsEveryChange: boolean) {
    const hasWorked = await change(grant, () =>
      put(grant.principal_id, {
        capability: grant.capability,
        getsEveryChange,
        version: null,
      }),
    );
    if (hasWorked) forgetChangesSent(grant.principal_id);
  }

  async function sendChanges(grant: GrantResponse) {
    const teamId = grant.principal_id;
    const before = { version: grant.agent_graph_version };
    setBeforeSend((all) => ({ ...all, [teamId]: before }));
    const hasWorked = await change(grant, () =>
      put(grant.principal_id, { ...termsOf(grant), version: null }),
    );
    if (
      hasWorked ||
      listed(grant)?.agent_graph_version !== grant.agent_graph_version
    )
      return;
    // They weren't sent, so they aren't theirs to undo if somebody else does.
    // Only this send's own: another may have started since.
    setBeforeSend((all) => {
      if (all[teamId] !== before) return all;
      const { [teamId]: _, ...others } = all;
      return others;
    });
  }

  async function takeChangesBack(grant: GrantResponse, version: number) {
    const hasWorked = await change(grant, () =>
      put(grant.principal_id, { ...termsOf(grant), version }),
    );
    if (hasWorked) forgetChangesSent(grant.principal_id);
  }

  /** Puts a team on a day of the workflow: it has that one and no other until
   *  somebody changes it. */
  async function putBack(
    grant: GrantResponse,
    day: EarlierDay,
    teamName: string,
  ) {
    const hasWorked = await change(grant, () =>
      put(grant.principal_id, {
        capability: grant.capability,
        getsEveryChange: false,
        version: day.isToday ? null : day.version,
      }),
    );
    const now = listed(grant);
    if (isClosed.current || !now || (!hasWorked && !hasBeenPutOn(now, day)))
      return;
    forgetChangesSent(grant.principal_id);
    sayPutBack({
      teamName,
      words: day.words,
      onUndo: () =>
        void change(now, () => put(grant.principal_id, termsOf(grant))),
    });
  }

  /** Its row stays, greyed, until the dialog closes. Remembered before the
   *  answer, which can get lost: the row greys once the list lacks it. */
  async function stop(grant: GrantResponse) {
    const teamId = grant.principal_id;
    const before = stopped.find((old) => old.principal_id === teamId);
    // Its place in the list is the one it had when the box opened.
    const row = {
      ...grant,
      created_at: before?.created_at ?? grant.created_at,
    };
    setStopped((all) => [...all.filter((old) => old !== before), row]);
    const hasWorked = await act({ teamId, action: "stop" }, () =>
      remove(grant),
    );
    if (hasWorked) forgetNotes(teamId);
    // It wasn't stopped, so it isn't theirs to undo if somebody else does it.
    else if (listed(grant))
      setStopped((all) =>
        all.flatMap((old) => (old !== row ? [old] : before ? [before] : [])),
      );
  }

  async function undoShare(grant: GrantResponse) {
    if (
      await act({ teamId: grant.principal_id, action: "stop" }, () =>
        remove(grant),
      )
    )
      forgetNotes(grant.principal_id);
  }

  /** A new share like the one stopped: the server knows no other way back. */
  function shareAgain(grant: GrantResponse) {
    forgetNotes(grant.principal_id);
    return act({ teamId: grant.principal_id, action: "share" }, () =>
      put(grant.principal_id, termsOf(grant)),
    );
  }

  return {
    justSharedIds,
    sentFrom,
    stopped,
    failure,
    busyTeamId,
    clearFailure: () => setFailure(null),
    share,
    changeLevel,
    changeKept,
    sendChanges,
    takeChangesBack,
    putBack,
    stop,
    undoShare,
    shareAgain,
  };
}

export type ShareActions = ReturnType<typeof useShareActions>;

/** The terms it has now. A change that leaves out its version would move the
 *  team to the newest. */
function termsOf(grant: GrantResponse): Terms {
  return {
    capability: grant.capability,
    getsEveryChange: grant.follow_latest,
    version: grant.follow_latest ? null : grant.agent_graph_version,
  };
}

/** Whether it worked after all, and only its answer got lost. Any other version
 *  is somebody else's doing, which isn't this person's to undo. */
function hasBeenPutOn(now: GrantResponse, day: EarlierDay) {
  return !now.follow_latest && now.agent_graph_version === day.version;
}

/** What a team's row says went wrong. Nothing once the list shows that it
 *  worked after all, and only its answer got lost. */
export function failureWords(
  failure: Failure | null,
  grant: GrantResponse,
  isStopped: boolean,
) {
  if (failure?.teamId !== grant.principal_id) return null;
  if (failure.action === "share")
    return isStopped ? "We couldn't share it. Try again." : null;
  if (isStopped) return null;
  if (failure.action === "stop") return "We couldn't stop sharing. Try again.";
  const { before } = failure;
  const hasChanged =
    before?.capability !== grant.capability ||
    before.follow_latest !== grant.follow_latest ||
    before.agent_graph_version !== grant.agent_graph_version;
  return hasChanged ? null : "We couldn't change it. Try again.";
}
