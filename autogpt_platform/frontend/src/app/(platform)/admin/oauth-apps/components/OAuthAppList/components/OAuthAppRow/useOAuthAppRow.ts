"use client";

import { useState } from "react";

import { usePatchV2UpdateOauthApp } from "@/app/api/__generated__/endpoints/admin/admin";
import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import { toast } from "@/components/molecules/Toast/use-toast";

import { getErrorMessage } from "../../../../helpers";
import { useRefreshOAuthApps } from "../../../../useRefreshOAuthApps";

export function useOAuthAppRow(app: AdminOAuthApp) {
  const refresh = useRefreshOAuthApps();
  const turningOn = !app.is_active;
  const [isConfirmingTurnOff, setConfirmingTurnOff] = useState(false);

  const update = usePatchV2UpdateOauthApp({
    mutation: {
      onSuccess: async () => {
        await refresh();
        setConfirmingTurnOff(false);
        toast({
          title: turningOn ? `Turned on ${app.name}` : `Turned off ${app.name}`,
          variant: "success",
        });
      },
      onError: (error) => {
        toast({
          title: turningOn
            ? `Couldn't turn on ${app.name}`
            : `Couldn't turn off ${app.name}`,
          description: getErrorMessage(error),
          variant: "destructive",
        });
      },
    },
  });

  function toggleActive() {
    if (turningOn) {
      update.mutate({ appId: app.id, data: { is_active: true } });
      return;
    }
    setConfirmingTurnOff(true);
  }

  function confirmTurnOff() {
    update.mutate({ appId: app.id, data: { is_active: false } });
  }

  function cancelTurnOff() {
    setConfirmingTurnOff(false);
  }

  return {
    toggleActive,
    confirmTurnOff,
    cancelTurnOff,
    isConfirmingTurnOff,
    isToggling: update.isPending,
    turningOn,
  };
}
