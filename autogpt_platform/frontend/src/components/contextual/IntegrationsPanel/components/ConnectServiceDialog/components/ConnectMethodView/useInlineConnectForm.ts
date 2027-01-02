"use client";

import { toastIfConnectPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { useContext, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { postV1CreateCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";
import { CredentialsActionsContext } from "@/providers/agent-credentials/credentials-provider";
import { clearSignInFailure } from "@/lib/sign-in-failure";
import { usePinToConnectionsOrg } from "@/providers/agent-credentials/connections-org";
import { pinnedOrgOf } from "@/services/org-team/headers";
import { useConnectingFor } from "../../owner/ConnectOwner";

interface Args {
  provider: string;
  successTitle: string;
  failureTitle: string;
  onSuccess: (credential?: CredentialsMetaResponse) => void;
}

/** Submit path for the method cards that save a credential themselves rather
 *  than through the panel footer's Continue — host-scoped and user/password. */
export function useInlineConnectForm({
  provider,
  successTitle,
  failureTitle,
  onSuccess,
}: Args) {
  const queryClient = useQueryClient();
  const credentialsActions = useContext(CredentialsActionsContext);
  const pin = usePinToConnectionsOrg();
  const [isPending, setIsPending] = useState(false);
  // Whoever gives it on says what became of it.
  const { isForOthers, hold, readyToMake } = useConnectingFor();

  async function submit(body: Parameters<typeof postV1CreateCredentials>[1]) {
    const release = hold();
    const request = pin();
    setIsPending(true);
    clearSignInFailure();
    try {
      await readyToMake();
      // customMutator throws on non-2xx, so reaching this line means success.
      const created = await postV1CreateCredentials(provider, body, request);

      if (!isForOthers) toast({ title: successTitle, variant: "success" });
      await invalidateConnectionQueries(queryClient);
      // Invalidation emits no cache event unless something already
      // subscribed to the credentials query.
      credentialsActions?.reload();
      // Narrow by shape, not status code, so a 201 ↔ 200 swap cannot break
      // this; only the success payload carries an id.
      onSuccess("id" in created.data ? created.data : undefined);
    } catch (error) {
      if (toastIfConnectPlanRequired(error, provider, pinnedOrgOf(request)))
        return;
      toast({
        title: failureTitle,
        description:
          error instanceof Error ? error.message : "Unexpected error",
        variant: "destructive",
      });
    } finally {
      setIsPending(false);
      release();
    }
  }

  return { submit, isPending };
}
