"use client";

import { useState } from "react";
import { zodResolver } from "@hookform/resolvers/zod";
import { useForm } from "react-hook-form";

import { usePostV2RegisterOauthApp } from "@/app/api/__generated__/endpoints/admin/admin";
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
  onClose: () => void;
}

export function useRegisterOAuthAppForm({ onClose }: Args) {
  const [registered, setRegistered] = useState<RegisteredOAuthApp | null>(null);
  const refresh = useRefreshOAuthApps();
  const mutation = usePostV2RegisterOauthApp();

  const form = useForm<RegisterOAuthAppValues>({
    resolver: zodResolver(registerOAuthAppSchema),
    defaultValues: EMPTY_REGISTER_VALUES,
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

  function handleClose() {
    setRegistered(null);
    form.reset(EMPTY_REGISTER_VALUES);
    onClose();
  }

  return {
    form,
    registered,
    isPending: mutation.isPending,
    handleSubmit,
    handleClose,
  };
}
