"use client";

import { useDeleteV2DeleteOauthApp } from "@/app/api/__generated__/endpoints/admin/admin";
import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import { toast } from "@/components/molecules/Toast/use-toast";

import { getErrorMessage } from "../../helpers";
import { useRefreshOAuthApps } from "../../useRefreshOAuthApps";

interface Args {
  app: AdminOAuthApp;
  onClose: () => void;
}

export function useDeleteOAuthApp({ app, onClose }: Args) {
  const refresh = useRefreshOAuthApps();
  const mutation = useDeleteV2DeleteOauthApp({
    mutation: {
      onSuccess: async () => {
        await refresh();
        toast({ title: `Deleted ${app.name}`, variant: "success" });
        onClose();
      },
      onError: (error) => {
        toast({
          title: `Couldn't delete ${app.name}`,
          description: getErrorMessage(error),
          variant: "destructive",
        });
      },
    },
  });

  function confirmDelete() {
    mutation.mutate({ appId: app.id });
  }

  return { confirmDelete, isPending: mutation.isPending };
}
