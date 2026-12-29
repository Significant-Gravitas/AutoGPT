"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useForm } from "react-hook-form";
import { z } from "zod";

import {
  useDeleteV2RevokeInvitation,
  useGetV2ListPendingInvitations,
  usePostV2CreateInvitation,
  usePostV2ResendInvitation,
} from "@/app/api/__generated__/endpoints/invitations/invitations";
import { useGetV2ListWorkspaces } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { InvitationCreateResponse } from "@/app/api/__generated__/models/invitationCreateResponse";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { toast } from "@/components/molecules/Toast/use-toast";

import { refreshPeople } from "../MembersSection/refreshPeople";
import { ORG_ROLE_VALUES, roleToFlags } from "../OrgRoleSelect/roleAccess";
import {
  getSeatRefusal,
  sentInvitation,
  sentToast,
  type SentInvitation,
} from "./helpers";

const inviteSchema = z.object({
  email: z.string().trim().email("Enter a valid email address"),
  role: z.enum(ORG_ROLE_VALUES),
  teamIds: z.array(z.string()),
});

export type InviteFormValues = z.infer<typeof inviteSchema>;

interface Args {
  orgId: string;
  isAdmin: boolean;
}

export function useInvitationsSection({ orgId, isAdmin }: Args) {
  const queryClient = useQueryClient();
  const [revokingId, setRevokingId] = useState<string | null>(null);
  const [resendingId, setResendingId] = useState<string | null>(null);
  const [seatRefusal, setSeatRefusal] = useState<string | null>(null);
  const [sent, setSent] = useState<SentInvitation | null>(null);

  const invitationsQuery = useGetV2ListPendingInvitations(orgId, undefined, {
    query: {
      enabled: isAdmin,
      select: (res) => res.data as InvitationResponse[],
    },
  });

  const teamsQuery = useGetV2ListWorkspaces(orgId, undefined, {
    query: {
      enabled: isAdmin && Boolean(orgId),
      select: (res) => res.data as TeamResponse[],
    },
  });

  const orgTeams = teamsQuery.data ?? [];

  const assignableTeams = orgTeams.filter((team) => !team.is_default);

  const teamNameById = new Map(orgTeams.map((team) => [team.id, team.name]));

  const form = useForm<InviteFormValues>({
    resolver: zodResolver(inviteSchema),
    defaultValues: { email: "", role: "member", teamIds: [] },
    mode: "onChange",
  });
  const role = form.watch("role");

  const { mutateAsync: createInvitation, isPending: isInviting } =
    usePostV2CreateInvitation({
      mutation: {
        onError: (error) => {
          const refusal = getSeatRefusal(error);
          if (refusal) {
            setSeatRefusal(refusal);
            return;
          }
          toast({
            title: "Couldn't create the invitation",
            description:
              error instanceof Error ? error.message : "Please try again.",
            variant: "destructive",
          });
        },
      },
    });

  const { mutateAsync: revokeInvitation } = useDeleteV2RevokeInvitation({
    mutation: {
      onError: (error) => {
        toast({
          title: "Failed to revoke invitation",
          description:
            error instanceof Error ? error.message : "Please try again.",
          variant: "destructive",
        });
      },
    },
  });

  async function handleInvite(values: InviteFormValues) {
    const flags = roleToFlags(values.role);
    setSeatRefusal(null);
    let response;
    try {
      response = await createInvitation({
        orgId,
        data: {
          email: values.email,
          is_admin: flags.is_admin,
          is_billing_manager: flags.is_billing_manager,
          team_ids: values.teamIds,
        },
      });
    } catch {
      return;
    }
    showSent(sentInvitation(response.data as InvitationCreateResponse, false));
    form.reset();
    void refreshPeople(queryClient, orgId);
  }

  function showSent(invitation: SentInvitation) {
    setSent(invitation);
    toast({ ...sentToast(invitation), variant: "success" });
  }

  const { mutateAsync: resendInvitation } = usePostV2ResendInvitation({
    mutation: {
      onError: (error) => {
        const refusal = getSeatRefusal(error);
        if (refusal) {
          setSeatRefusal(refusal);
          return;
        }
        toast({
          title: "Failed to resend invitation",
          description:
            error instanceof Error ? error.message : "Please try again.",
          variant: "destructive",
        });
      },
    },
  });

  async function handleRevoke(invitation: InvitationResponse) {
    setRevokingId(invitation.id);
    try {
      await revokeInvitation({ orgId, invitationId: invitation.id });
      toast({
        title: `Invitation to ${invitation.email} revoked`,
        variant: "success",
      });
      // Its link no longer works, so stop offering it.
      if (sent?.email === invitation.email) setSent(null);
      // Revoking frees the seat the invitation held.
      setSeatRefusal(null);
      void refreshPeople(queryClient, orgId);
    } catch {
      return;
    } finally {
      setRevokingId(null);
    }
  }

  async function handleResend(invitation: InvitationResponse) {
    setResendingId(invitation.id);
    setSeatRefusal(null);
    try {
      const response = await resendInvitation({
        orgId,
        invitationId: invitation.id,
      });
      showSent(sentInvitation(response.data as InvitationCreateResponse, true));
      void refreshPeople(queryClient, orgId);
    } catch {
      return;
    } finally {
      setResendingId(null);
    }
  }

  return {
    form,
    invitations: invitationsQuery.data ?? [],
    assignableTeams,
    teamNameById,
    isLoading: invitationsQuery.isLoading,
    isInviting,
    seatRefusal,
    sent,
    roleNeedsVerifiedAddress: role !== "member",
    revokingId,
    resendingId,
    handleInvite,
    handleRevoke,
    handleResend,
    dismissSent: () => setSent(null),
  };
}
