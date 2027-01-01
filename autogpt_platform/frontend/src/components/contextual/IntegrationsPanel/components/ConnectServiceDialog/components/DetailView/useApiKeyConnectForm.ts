"use client";

import { toastIfConnectPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { useContext, useState } from "react";
import { zodResolver } from "@hookform/resolvers/zod";
import { useForm } from "react-hook-form";
import { useQueryClient } from "@tanstack/react-query";

import { postV1CreateCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";
import { CredentialsActionsContext } from "@/providers/agent-credentials/credentials-provider";
import { clearSignInFailure } from "@/lib/sign-in-failure";
import { usePinToConnectionsOrg } from "@/providers/agent-credentials/connections-org";
import { pinnedOrgOf } from "@/services/org-team/headers";

import {
  apiKeyConnectSchema,
  dateInputToEndOfLocalDayUnix,
  type ApiKeyConnectFormValues,
} from "./schema";
import { useConnectingFor } from "../../owner/ConnectOwner";

interface Args {
  provider: string;
  onSuccess: (credential?: CredentialsMetaResponse) => void;
}

export function useApiKeyConnectForm({ provider, onSuccess }: Args) {
  const queryClient = useQueryClient();
  const credentialsActions = useContext(CredentialsActionsContext);
  const pin = usePinToConnectionsOrg();
  const [isPending, setIsPending] = useState(false);
  // Whoever gives it on says what became of it.
  const { isForOthers, hold, readyToMake } = useConnectingFor();

  const form = useForm<ApiKeyConnectFormValues>({
    resolver: zodResolver(apiKeyConnectSchema),
    defaultValues: { title: "", apiKey: "", expiresAt: "" },
    mode: "onChange",
  });

  async function handleSubmit(values: ApiKeyConnectFormValues) {
    const release = hold();
    const request = pin();
    setIsPending(true);
    clearSignInFailure();
    try {
      await readyToMake();
      // customMutator throws on non-2xx, so reaching this line means success.
      // Trust HTTP semantics rather than pinning to a specific 2xx code —
      // proxies / future backend changes can swap 201 ↔ 200 without this
      // breaking and silently failing in production.
      const created = await postV1CreateCredentials(
        provider,
        {
          provider,
          type: "api_key",
          title: values.title,
          api_key: values.apiKey,
          expires_at: dateInputToEndOfLocalDayUnix(values.expiresAt),
        },
        request,
      );

      if (!isForOthers) toast({ title: "API key saved", variant: "success" });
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
        title: "Couldn't save API key",
        description:
          error instanceof Error ? error.message : "Unexpected error",
        variant: "destructive",
      });
    } finally {
      setIsPending(false);
      release();
    }
  }

  return { form, handleSubmit, isPending };
}
