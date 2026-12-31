"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState } from "react";

import {
  useDeleteV2RevokeInvitation,
  usePostV2CreateInvitation,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import {
  getGetV2GetOrganizationPlanQueryKey,
  type getV2GetOrganizationPlanResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { hourlyLimitReached } from "@/services/org-team/invitation-words";

import { refreshPeople } from "../../../../refreshPeople";
import { roleToFlags, type OrgRole } from "../../../../roleAccess";
import { sentInvitation } from "../../invitationLink";
import { seatCount } from "../../plan";
import {
  inviteLine,
  isSameAddress,
  readAddresses,
  withoutRepeats,
  type Address,
} from "./helpers";
import type { Outcome, Result } from "./results";

interface Args {
  org: OrgResponse;
  members: OrgMemberResponse[];
  invitations: InvitationResponse[];
  plan: OrgPlanResponse | undefined;
  isOwner: boolean;
  ownerName: string | null;
}

export function useInviteDialog({
  org,
  members,
  invitations,
  plan,
  isOwner,
  ownerName,
}: Args) {
  const queryClient = useQueryClient();
  const [emails, setEmails] = useState<string[]>([]);
  const [draft, setDraft] = useState("");
  const [role, setRole] = useState<OrgRole>("member");
  const [teamIds, setTeamIds] = useState<string[]>([]);
  const [isChoosingTeams, setIsChoosingTeams] = useState(false);
  // Which one is on its way, counted from 1, of how many.
  const [sending, setSending] = useState<{ at: number; of: number } | null>(
    null,
  );
  const [retrying, setRetrying] = useState<string | null>(null);
  const [results, setResults] = useState<Result[] | null>(null);
  const timesSent = useRef(0);
  // The answers hold the links, so nothing keeps them after the dialog.
  const { mutateAsync: createInvitation } = usePostV2CreateInvitation({
    mutation: { gcTime: 0 },
  });
  const { mutateAsync: revokeInvitation } = useDeleteV2RevokeInvitation();

  const seats = seatCount(plan);

  function read(list: string[]) {
    return readAddresses({
      emails: list,
      role,
      members,
      invitations,
      freeSeats: seats?.free ?? null,
      isOwner,
      ownerName,
    });
  }

  const addresses = read(emails);
  // What is still in the field counts too, so that sending never leaves it
  // behind without a word.
  const typed = draft.trim();
  const toSend = typed ? read(withoutRepeats([...emails, typed])) : addresses;

  function addEmails(added: string[]) {
    setEmails((current) => withoutRepeats([...current, ...added]));
  }

  function removeEmail(email: string) {
    setEmails((current) =>
      current.filter((other) => !isSameAddress(other, email)),
    );
  }

  function toggleTeam(teamId: string) {
    setTeamIds((current) =>
      current.includes(teamId)
        ? current.filter((id) => id !== teamId)
        : [...current, teamId],
    );
  }

  // One request for each address: whatever is wrong with one, the others go.
  async function send({ email, expired }: Address): Promise<Outcome> {
    try {
      if (expired) await takeBack(expired);
      const response = await createInvitation({
        orgId: org.id,
        data: { email, ...roleToFlags(role), team_ids: teamIds },
      });
      if (response.status !== 200) return failed("Please try again.");
      return { kind: "sent", sent: sentInvitation(response.data) };
    } catch (error) {
      if (error instanceof ApiError && error.status === 429)
        return {
          kind: "refused",
          isForAll: true,
          reason: `Not sent. ${hourlyLimitReached(org.name)}`,
        };
      return failed(error instanceof Error ? error.message : "");
    }
  }

  // Someone may have taken it back already; if it still stands in the way, the
  // new one is refused and says so.
  async function takeBack(invitation: InvitationResponse) {
    try {
      await revokeInvitation({ orgId: org.id, invitationId: invitation.id });
    } catch {
      return;
    }
  }

  async function handleSend() {
    const list = toSend;
    const total = list.filter((address) => address.isSent).length;
    const done: Result[] = [];
    let count = 0;
    let refusal: Outcome | null = null;
    for (const address of list) {
      if (!address.isSent) {
        done.push({ email: address.email, outcome: leftOut(address) });
        continue;
      }
      if (refusal) {
        done.push({ email: address.email, outcome: refusal });
        continue;
      }
      count += 1;
      setSending({ at: count, of: total });
      const outcome = await send(address);
      done.push({ email: address.email, outcome });
      if (outcome.kind === "refused" && outcome.isForAll) refusal = outcome;
    }
    timesSent.current += 1;
    const thisTime = timesSent.current;
    setResults(done);
    setSending(null);
    const refreshed = refreshPeople(queryClient, org.id);
    if (done.some(({ outcome }) => outcome.kind === "failed")) {
      await refreshed;
      // More may have been invited since: their own reading offers what is free.
      if (thisTime === timesSent.current) offerSeatsLeft();
    }
  }

  // One that failed may have left its seat to somebody who got none.
  function offerSeatsLeft() {
    const now = queryClient.getQueryState<getV2GetOrganizationPlanResponse>(
      getGetV2GetOrganizationPlanQueryKey(org.id),
    );
    // Still marked as old when it couldn't be read again.
    if (now?.isInvalidated || now?.data?.status !== 200) return;
    const free = seatCount(now.data.data)?.free ?? 0;
    setResults((current) => {
      const helped = (current ?? [])
        .filter(({ outcome }) => outcome.kind === "no-seat")
        .slice(0, free)
        .map(({ email }) => email);
      return (
        current?.map((result) =>
          helped.includes(result.email)
            ? { ...result, outcome: failed("A seat is free again.") }
            : result,
        ) ?? null
      );
    });
  }

  async function handleRetry(email: string) {
    const address = read([email])[0];
    setRetrying(email);
    const outcome = address.isSent ? await send(address) : leftOut(address);
    setResults(
      (current) =>
        current?.map((result) =>
          result.email === email ? { email, outcome } : result,
        ) ?? null,
    );
    setRetrying(null);
    void refreshPeople(queryClient, org.id);
  }

  function handleInviteMore() {
    setEmails([]);
    setDraft("");
    setRole("member");
    setTeamIds([]);
    setResults(null);
  }

  return {
    addresses,
    draft,
    setDraft,
    addEmails,
    removeEmail,
    role,
    setRole,
    teamIds,
    toggleTeam,
    isChoosingTeams,
    setIsChoosingTeams,
    toSend,
    line: inviteLine({ addresses: toSend, seats, role }),
    sending,
    retrying,
    results,
    handleSend,
    handleRetry,
    handleInviteMore,
  };
}

function failed(message: string): Outcome {
  return {
    kind: "failed",
    reason: `Not sent. ${message || "Please try again."}`,
  };
}

function leftOut({ kind, reason = "" }: Address): Outcome {
  if (kind === "no-seat") return { kind: "no-seat", reason };
  if (kind === "member" || kind === "invited")
    return { kind: "not-needed", reason };
  return { kind: "refused", reason };
}
