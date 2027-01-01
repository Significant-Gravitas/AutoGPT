"use client";

import { useContext, useState } from "react";
import { type QueryClient, useQueryClient } from "@tanstack/react-query";

import { postV1CreateCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { toastIfPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";
import type { SaveableSecret } from "@/lib/secret-detection";
import { CredentialsActionsContext } from "@/providers/agent-credentials/credentials-provider";
import { useOrgConnectionScope } from "@/services/credentials/useOrgConnectionScope";
import { grantToExpert } from "@/services/experts/grant-to-expert";

import { useCopilotTenantScope } from "../../../../CopilotTenantScopeContext";
import { defaultConnectionName } from "./helpers";

interface Args {
  secret: SaveableSecret;
  expertId?: string | null;
  expertName?: string | null;
  onSaved: (credential: CredentialsMetaResponse) => void;
}

export function useSaveSecretDialog({
  secret,
  expertId,
  expertName,
  onSaved,
}: Args) {
  const queryClient = useQueryClient();
  const credentialsActions = useContext(CredentialsActionsContext);
  // It is saved, and the expert granted it, in the chat's organization, whose
  // plan the server then asks for. The open one can be another.
  const tenantScope = useCopilotTenantScope();
  const credentialsScope = useOrgConnectionScope(
    "credentials",
    tenantScope.organizationId,
  );
  const [name, setName] = useState(() =>
    defaultConnectionName(secret, new Date()),
  );
  const [isSaving, setIsSaving] = useState(false);
  const canSave = name.trim().length > 0 && !isSaving;

  async function save() {
    if (!canSave) return;
    setIsSaving(true);
    const credential = await saveConnection({
      secret,
      title: name.trim(),
      expertId,
      expertName,
      queryClient,
      organizationId: tenantScope.organizationId,
      request: credentialsScope.request,
      reload: () => credentialsActions?.reload(),
    });
    setIsSaving(false);
    if (credential) onSaved(credential);
  }

  return { name, setName, canSave, isSaving, save };
}

interface SaveArgs {
  secret: SaveableSecret;
  title: string;
  expertId?: string | null;
  expertName?: string | null;
  queryClient: QueryClient;
  organizationId: string | null;
  request: RequestInit;
  reload: () => void;
}

/** The same request Settings › Integrations sends for an API key. Says what
 *  happened in a toast, and returns the new connection, or null when it was
 *  not saved. */
async function saveConnection({
  secret,
  title,
  expertId,
  expertName,
  queryClient,
  organizationId,
  request,
  reload,
}: SaveArgs): Promise<CredentialsMetaResponse | null> {
  let credential: CredentialsMetaResponse;
  try {
    const created = await postV1CreateCredentials(
      secret.provider,
      {
        provider: secret.provider,
        type: "api_key",
        title,
        api_key: secret.value,
      },
      request,
    );
    if (!("id" in created.data)) throw new Error("Unexpected response");
    credential = created.data;
  } catch (error) {
    if (
      !toastIfPlanRequired(
        error,
        "Saving a connection needs an active plan",
        organizationId,
      )
    )
      toast({
        title: "Couldn't save the connection",
        description:
          error instanceof Error ? error.message : "Unexpected error",
        variant: "destructive",
      });
    return null;
  }
  // Not awaited, here or after the grant: the key leaves the message once it
  // is saved, however long the lists take to refresh.
  void invalidateConnectionQueries(queryClient);
  reload();
  if (!expertId) {
    toast({ title: "Saved to your account", variant: "success" });
    return credential;
  }
  // The connection belongs to the account; an expert only sees the accounts
  // granted to it.
  const expert = expertName ?? "this expert";
  const isShared = await grantToExpert(
    queryClient,
    expertId,
    credential.id,
    request,
    { awaitRefresh: false },
  );
  if (isShared)
    toast({
      title: `Saved to your account and shared with ${expert}`,
      variant: "success",
    });
  else
    toast({
      title: `Saved to your account, but not shared with ${expert}`,
      description: "Grant it from the Integrations tab.",
      variant: "destructive",
    });
  return credential;
}
