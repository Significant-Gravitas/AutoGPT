"use client";

import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV2GetOrganizationDetailsQueryKey,
  usePatchV2UpdateOrganization,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

interface Args {
  org: OrgResponse;
  onSaved: () => void;
}

export function useMembersComputersSection({ org, onSaved }: Args) {
  const isShown = useGetFlag(Flag.LOCAL_PC_EXECUTOR);
  const computers = useSetting("members_computers_allowed", { org, onSaved });
  const screens = useSetting("members_screens_allowed", { org, onSaved });
  return {
    isShown,
    computers,
    screens: { ...screens, isOn: computers.isOn && screens.isOn },
  };
}

type Setting = "members_computers_allowed" | "members_screens_allowed";

// One switch, which saves as it is toggled. It shows what was asked for while
// that is being saved, and what is stored again if it can't be. Each has its
// own request, so both can be changed in one go.
function useSetting(setting: Setting, { org, onSaved }: Args) {
  const queryClient = useQueryClient();
  const { mutate, isPending, variables } = usePatchV2UpdateOrganization({
    mutation: {
      onSuccess: (saved) => {
        queryClient.setQueryData(
          getGetV2GetOrganizationDetailsQueryKey(org.id),
          saved,
        );
        onSaved();
      },
      onError: (error) => {
        toast({
          title: "Failed to update organization",
          description:
            error instanceof Error ? error.message : "Please try again.",
          variant: "destructive",
        });
      },
    },
  });
  // Missing only from a server that is still being updated, where it is on.
  const stored = org[setting] ?? true;
  const isOn = (isPending ? variables.data[setting] : stored) ?? stored;

  function toggle() {
    if (isPending) return;
    mutate({ orgId: org.id, data: { [setting]: !isOn } });
  }

  return { isOn, toggle };
}
