"use client";

import { useContext, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { postV1CreateCredentials } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { toastIfPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { invalidateConnectionQueries } from "@/lib/react-query/invalidateConnections";
import type { SaveableSecret } from "@/lib/secret-detection";
import { CredentialsActionsContext } from "@/providers/agent-credentials/credentials-provider";
import { grantToExpert } from "@/services/experts/grant-to-expert";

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
  const [name, setName] = useState(() =>
    defaultConnectionName(secret, new Date()),
  );
  const [isSaving, setIsSaving] = useState(false);
  const canSave = name.trim().length > 0 && !isSaving;

  // The same request Settings › Integrations sends for an API key.
  async function save() {
    if (!canSave) return;
    setIsSaving(true);
    try {
      const created = await postV1CreateCredentials(secret.provider, {
        provider: secret.provider,
        type: "api_key",
        title: name.trim(),
        api_key: secret.value,
      });
      if (!("id" in created.data)) throw new Error("Unexpected response");
      await invalidateConnectionQueries(queryClient);
      credentialsActions?.reload();
      // An expert only sees the accounts granted to it.
      if (
        expertId &&
        !(await grantToExpert(queryClient, expertId, created.data.id))
      ) {
        toast({
          title: `Saved, but could not give ${expertName ?? "this expert"} access`,
          description: "Grant it from the Integrations tab.",
          variant: "destructive",
        });
      } else {
        toast({ title: "Saved as a connection", variant: "success" });
      }
      onSaved(created.data);
    } catch (error) {
      if (
        toastIfPlanRequired(error, "Saving a connection needs an active plan")
      )
        return;
      toast({
        title: "Couldn't save the connection",
        description:
          error instanceof Error ? error.message : "Unexpected error",
        variant: "destructive",
      });
    } finally {
      setIsSaving(false);
    }
  }

  return { name, setName, canSave, isSaving, save };
}
