"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { useForm } from "react-hook-form";

import { usePatchV2UpdateOauthApp } from "@/app/api/__generated__/endpoints/admin/admin";
import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import { toast } from "@/components/molecules/Toast/use-toast";

import {
  getErrorMessage,
  getServerFieldErrors,
  oauthAppFieldsSchema,
  showServerErrors,
  type OAuthAppFieldValues,
} from "../../helpers";
import { useRefreshOAuthApps } from "../../useRefreshOAuthApps";
import { getChangedFields, toFormValues } from "./helpers";

interface Args {
  app: AdminOAuthApp;
  onClose: () => void;
}

export function useEditOAuthAppForm({ app, onClose }: Args) {
  const refresh = useRefreshOAuthApps();
  const mutation = usePatchV2UpdateOauthApp();

  const form = useForm<OAuthAppFieldValues>({
    resolver: zodResolver(oauthAppFieldsSchema),
    defaultValues: toFormValues(app),
    mode: "onChange",
  });

  async function handleSubmit(values: OAuthAppFieldValues) {
    const changes = getChangedFields(app, values);
    if (Object.keys(changes).length === 0) {
      onClose();
      return;
    }
    try {
      await mutation.mutateAsync({ appId: app.id, data: changes });
      await refresh();
      toast({ title: `Saved ${values.name}`, variant: "success" });
      onClose();
    } catch (error) {
      const fieldErrors = getServerFieldErrors(error);
      if (fieldErrors) {
        showServerErrors(form, fieldErrors);
        return;
      }
      toast({
        title: `Couldn't save ${app.name}`,
        description: getErrorMessage(error),
        variant: "destructive",
      });
    }
  }

  return { form, isPending: mutation.isPending, handleSubmit };
}
