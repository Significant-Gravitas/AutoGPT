import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";

import {
  getListTeamExpertConnectionsQueryKey,
  giveTeamExpertConnection,
  listTeamExpertConnections,
  takeTeamExpertConnection,
} from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { NAMES } from "@/components/contextual/SharedConnections/google-parts";
import { refreshTeamExperts } from "@/components/contextual/SharedConnections/refreshConnections";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

type UsedList = Awaited<ReturnType<typeof listTeamExpertConnections>>;

// By expert, the services whose change failed after the list was closed. A
// change can outlive the opening it was made in, and there is one message.
const asTheyWere = new Map<string, string[]>();

interface Args {
  orgID: string;
  expert: TeamExpert;
  /** While it isn't, what fails is said in a message instead. */
  isShown: boolean;
}

interface Change {
  connectionID: string;
  service: string;
  isOn: boolean;
}

/** Turns an expert's connections on and off, several at a time. What each
 *  answer is about is only its own connection: another one may have been
 *  changed since the server wrote it. */
export function useSwitches({ orgID, expert, isShown }: Args) {
  const queryClient = useQueryClient();
  const request = getTenantRequestInit(orgID, null);
  const usedKey = getListTeamExpertConnectionsQueryKey(
    orgID,
    expert.team_id,
    expert.id,
  );
  // What was just switched, until the server's own answer shows it.
  const [switched, setSwitched] = useState<Record<string, boolean>>({});
  const [failures, setFailures] = useState<Record<string, string>>({});
  const isShownRef = useRef(isShown);
  useEffect(() => {
    isShownRef.current = isShown;
    // The switches say it again.
    if (isShown) asTheyWere.delete(expert.id);
    return () => {
      isShownRef.current = false;
    };
  }, [isShown, expert.id]);

  /** Whether it was saved. If not, it has been said. */
  async function change({ connectionID, service, isOn }: Change) {
    setFailures((before) => leaveOut(before, connectionID));
    setSwitched((before) => ({ ...before, [connectionID]: isOn }));
    const outcome = await save(connectionID, isOn);
    setSwitched((before) => leaveOut(before, connectionID));
    if (outcome === "saved") return true;
    if (outcome === "unknown") sayUnknown(connectionID, service);
    else sayRefused(connectionID, service, outcome.why);
    return false;
  }

  async function save(connectionID: string, isOn: boolean) {
    try {
      const list = await send(connectionID, isOn);
      keep(connectionID, list);
      void refreshTeamExperts(queryClient);
      return "saved";
    } catch (error) {
      if (!wasRefused(error)) {
        const isOnNow = await readIsOn(connectionID);
        if (isOnNow === null) return "unknown";
        if (isOnNow === isOn) return "saved";
      }
      return { why: whyNot(error) };
    }
  }

  async function send(connectionID: string, isOn: boolean) {
    if (isOn)
      return await giveTeamExpertConnection(
        orgID,
        expert.team_id,
        expert.id,
        { credential_id: connectionID },
        request,
      );
    await takeTeamExpertConnection(
      orgID,
      expert.team_id,
      expert.id,
      connectionID,
      request,
    );
    return null;
  }

  // The server may have done it although its answer got lost, and somebody
  // else may have been faster. Null when that can't be read.
  async function readIsOn(connectionID: string) {
    try {
      const list = await listTeamExpertConnections(
        orgID,
        expert.team_id,
        expert.id,
        request,
      );
      if (list.status !== 200) return null;
      keep(connectionID, list);
      void refreshTeamExperts(queryClient);
      return list.data.connections.some(({ id }) => id === connectionID);
    } catch {
      return null;
    }
  }

  // What is known to be saved stays, also when reading it all again fails.
  // `answer`: null once the connection is taken away.
  function keep(connectionID: string, answer: UsedList | null) {
    queryClient.setQueryData<UsedList>(usedKey, (list) => {
      if (list?.status !== 200) return answer ?? list;
      const others = list.data.connections.filter(
        ({ id }) => id !== connectionID,
      );
      const own =
        answer?.status === 200
          ? answer.data.connections.filter(({ id }) => id === connectionID)
          : [];
      return {
        ...list,
        data: { ...list.data, connections: [...others, ...own] },
      };
    });
  }

  function sayUnknown(connectionID: string, service: string) {
    const title = `We couldn't check whether the change to ${service} was saved`;
    const description = "Load this page again to see.";
    if (isShownRef.current) keepLine(connectionID, `${title}. ${description}`);
    else
      toast({ title, description, variant: "destructive", duration: Infinity });
  }

  function sayRefused(
    connectionID: string,
    service: string,
    why: string | null,
  ) {
    const title = `Couldn't change what ${expert.name} uses`;
    if (isShownRef.current) {
      keepLine(connectionID, `${title}. ${why ?? "Please try again."}`);
      return;
    }
    // The switch to press again is gone, so it says where things stand.
    const services = [
      ...new Set([...(asTheyWere.get(expert.id) ?? []), service]),
    ];
    asTheyWere.set(expert.id, services);
    const standing = `${NAMES.format(services)} ${services.length > 1 ? "are as they were" : "is as it was"}.`;
    toast({
      title,
      description: why ? `${standing} ${why}` : standing,
      variant: "destructive",
      duration: Infinity,
      onDismiss: () => asTheyWere.delete(expert.id),
      replaceKey: `not-changed-${expert.id}`,
    });
  }

  function keepLine(connectionID: string, line: string) {
    setFailures((before) => ({ ...before, [connectionID]: line }));
  }

  return {
    change,
    /** What was just pressed, or undefined once the server has answered. */
    switchedTo: (connectionID: string): boolean | undefined =>
      switched[connectionID],
    failures: [...new Set(Object.values(failures))],
  };
}

function leaveOut<T>(record: Record<string, T>, key: string) {
  const { [key]: _, ...rest } = record;
  return rest;
}

// Not when it wasn't found: it may be off already, or on no longer.
function wasRefused(error: unknown) {
  return (
    error instanceof ApiError &&
    error.status >= 400 &&
    error.status < 500 &&
    error.status !== 404
  );
}

// A plan that is missing or has ended, or no right to it any more: the server
// says why, and whom to ask. Null for anything else.
function whyNot(error: unknown) {
  return error instanceof ApiError && [402, 403].includes(error.status)
    ? error.message
    : null;
}
