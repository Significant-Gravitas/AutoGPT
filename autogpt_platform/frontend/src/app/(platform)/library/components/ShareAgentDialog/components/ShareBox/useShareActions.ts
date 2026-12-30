"use client";

import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import { useState } from "react";

import { shareFailureNeedsTeams } from "../../helpers";
import { type Terms, useShareRequests } from "./useShareRequests";

interface Args {
  orgId: string;
  graphId: string;
  refresh: () => void;
  refreshTeams: () => void;
}

/** What a team's row says was just done, with its Undo. */
export type Note =
  | { kind: "shared" }
  | { kind: "changes-sent"; previousVersion: number };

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
  const { put, remove } = useShareRequests(orgId, graphId);
  const [notes, setNotes] = useState<Record<string, Note | undefined>>({});
  const [stopped, setStopped] = useState<GrantResponse[]>([]);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [busyTeamId, setBusyTeamId] = useState<string | null>(null);

  async function act(attempt: Failure, send: () => Promise<void>) {
    setFailure(null);
    setBusyTeamId(attempt.teamId);
    try {
      await send();
      return true;
    } catch (error: unknown) {
      setFailure(attempt);
      if (shareFailureNeedsTeams(error)) refreshTeams();
      return false;
    } finally {
      setBusyTeamId(null);
      refresh();
    }
  }

  function change(grant: GrantResponse, send: () => Promise<void>) {
    return act(
      { teamId: grant.principal_id, action: "change", before: grant },
      send,
    );
  }

  function setNote(teamId: string, note?: Note) {
    setNotes((all) => ({ ...all, [teamId]: note }));
  }

  async function share(teamId: string, terms: Omit<Terms, "version">) {
    const hasWorked = await act({ teamId, action: "share" }, () =>
      put(teamId, { ...terms, version: null }),
    );
    if (hasWorked) setNote(teamId, { kind: "shared" });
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
    if (hasWorked) dropSentNote(grant.principal_id);
  }

  async function sendChanges(grant: GrantResponse) {
    const hasWorked = await change(grant, () =>
      put(grant.principal_id, { ...termsOf(grant), version: null }),
    );
    if (hasWorked)
      setNote(grant.principal_id, {
        kind: "changes-sent",
        previousVersion: grant.agent_graph_version,
      });
  }

  async function takeChangesBack(grant: GrantResponse, version: number) {
    const hasWorked = await change(grant, () =>
      put(grant.principal_id, { ...termsOf(grant), version }),
    );
    if (hasWorked) dropSentNote(grant.principal_id);
  }

  function dropSentNote(teamId: string) {
    setNotes((all) =>
      all[teamId]?.kind === "changes-sent"
        ? { ...all, [teamId]: undefined }
        : all,
    );
  }

  /** Its row stays, greyed, until the dialog closes. Remembered before the
   *  answer, which can get lost: the row greys once the list lacks it. */
  async function stop(grant: GrantResponse) {
    const teamId = grant.principal_id;
    setStopped((all) => {
      const before = all.find((old) => old.principal_id === teamId);
      return [
        ...all.filter((old) => old !== before),
        // Its place in the list is the one it had when the box opened.
        { ...grant, created_at: before?.created_at ?? grant.created_at },
      ];
    });
    if (
      await act({ teamId: grant.principal_id, action: "stop" }, () =>
        remove(grant),
      )
    )
      setNote(grant.principal_id);
  }

  async function undoShare(grant: GrantResponse) {
    if (
      await act({ teamId: grant.principal_id, action: "stop" }, () =>
        remove(grant),
      )
    )
      setNote(grant.principal_id);
  }

  /** A new share like the one stopped: the server knows no other way back. */
  function shareAgain(grant: GrantResponse) {
    return act({ teamId: grant.principal_id, action: "share" }, () =>
      put(grant.principal_id, termsOf(grant)),
    );
  }

  return {
    notes,
    stopped,
    failure,
    busyTeamId,
    clearFailure: () => setFailure(null),
    share,
    changeLevel,
    changeKept,
    sendChanges,
    takeChangesBack,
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
