"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import { useDeleteV1RemoveSharedCredential } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

import { refreshConnections } from "./refreshConnections";

interface Args {
  orgID: string;
  connection: SharedCredentialMeta;
  service: string;
  ownerName: string;
  onClose: () => void;
}

export function useRemoveConnectionDialog({
  orgID,
  connection,
  service,
  ownerName,
  onClose,
}: Args) {
  const queryClient = useQueryClient();
  const [isInUse, setIsInUse] = useState(false);
  const [hasFailed, setHasFailed] = useState(false);
  const { mutateAsync: remove, isPending: isRemoving } =
    useDeleteV1RemoveSharedCredential({
      request: getTenantRequestInit(orgID, null),
    });

  async function handleRemove() {
    let revoked: boolean | null = null;
    setHasFailed(false);
    try {
      const response = await remove({ credId: connection.id });
      if (response.status === 200) revoked = response.data.revoked;
    } catch (error) {
      // A trigger needs it: `HAS_TRIGGERS` in shared_credential_access.py.
      if (error instanceof ApiError && error.status === 409) setIsInUse(true);
      else setHasFailed(true);
      return;
    }
    const stillWorks = whatStillWorks(revoked);
    toast({
      title: `Removed ${service} from ${ownerName}`,
      description:
        stillWorks ?? (revoked ? `It is signed out at ${service}.` : undefined),
      variant: stillWorks ? "default" : "success",
      // It asks for something, so it stays until it is closed.
      duration: stillWorks ? Infinity : undefined,
    });
    onClose();
    void refreshConnections(queryClient);
  }

  /** Null when nothing is left to do. A key's dialog has said so before. */
  function whatStillWorks(revoked: boolean | null) {
    if (revoked === false)
      return `We couldn't sign it out at ${service}. Take away AutoGPT's access there too.`;
    return revoked === null && connection.type === "oauth2"
      ? `It may still work at ${service}. Take it away there too.`
      : null;
  }

  return { isRemoving, isInUse, hasFailed, handleRemove };
}
