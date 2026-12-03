"use client";

import { useState } from "react";
import { zodResolver } from "@hookform/resolvers/zod";
import { useForm } from "react-hook-form";

import { usePostV2RegisterOauthApp } from "@/app/api/__generated__/endpoints/admin/admin";
import type { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";
import type { RegisteredOAuthApp } from "@/app/api/__generated__/models/registeredOAuthApp";
import { toast } from "@/components/molecules/Toast/use-toast";

import {
  getErrorMessage,
  getServerFieldErrors,
  registerOAuthAppSchema,
  showServerErrors,
  type RegisterOAuthAppValues,
} from "../../helpers";
import { useRefreshOAuthApps } from "../../useRefreshOAuthApps";
import { EMPTY_REGISTER_VALUES, toCreateRequest } from "./helpers";

interface Args {
  scopes: APIKeyPermission[];
}

export function useRegisterOAuthAppForm({ scopes }: Args) {
  const [registered, setRegistered] = useState<RegisteredOAuthApp | null>(null);
  const refresh = useRefreshOAuthApps();
  // The answer carries a confidential app's secret, so it leaves the cache
  // when the dialog closes instead of five minutes later.
  const mutation = usePostV2RegisterOauthApp({ mutation: { gcTime: 0 } });

  const form = useForm<RegisterOAuthAppValues>({
    resolver: zodResolver(registerOAuthAppSchema),
    defaultValues: { ...EMPTY_REGISTER_VALUES, scopes },
    mode: "onChange",
  });

  async function handleSubmit(values: RegisterOAuthAppValues) {
    try {
      const response = await mutation.mutateAsync({
        data: toCreateRequest(values),
      });
      if (response.status !== 201) return;
      setRegistered(response.data);
      void refresh();
    } catch (error) {
      const fieldErrors = getServerFieldErrors(error);
      if (fieldErrors) {
        showServerErrors(form, fieldErrors);
        return;
      }
      toast({
        title: "Couldn't register the app",
        description: getErrorMessage(error),
        variant: "destructive",
      });
    }
  }

  return {
    form,
    registered,
    isPending: mutation.isPending,
    handleSubmit,
  };
}
