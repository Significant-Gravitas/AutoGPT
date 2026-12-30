"use client";

import {
  useGetV2CheckLocalPcExecutorOauthApp,
  usePostV2RegisterLocalPcExecutorOauthApp,
} from "@/app/api/__generated__/endpoints/admin/admin";
import { okData } from "@/app/api/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import { getErrorMessage } from "../../helpers";
import { useRefreshOAuthApps } from "../../useRefreshOAuthApps";

export function useLocalExecutorCard() {
  const refresh = useRefreshOAuthApps();
  const check = useGetV2CheckLocalPcExecutorOauthApp({
    query: { select: okData },
  });

  const registration = usePostV2RegisterLocalPcExecutorOauthApp({
    mutation: {
      onSuccess: async (response) => {
        await refresh();
        const outcome = okData(response)?.outcome;
        toast({
          title:
            outcome === "existing"
              ? "The Local PC app was already registered"
              : "Registered the Local PC app",
          variant: "success",
        });
      },
      onError: (error) => {
        toast({
          title: "Couldn't register the Local PC app",
          description: getErrorMessage(error),
          variant: "destructive",
        });
      },
    },
  });

  function register() {
    registration.mutate();
  }

  return {
    check: check.data,
    isLoading: check.isLoading,
    error: check.error,
    retry: check.refetch,
    register,
    isRegistering: registration.isPending,
  };
}
