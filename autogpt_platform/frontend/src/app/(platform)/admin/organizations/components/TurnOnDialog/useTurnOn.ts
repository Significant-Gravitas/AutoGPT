"use client";

import {
  useGetAdminGetOrganizationAccess,
  usePutAdminEnableOrganizationAccess,
} from "@/app/api/__generated__/endpoints/admin/admin";
import { okData } from "@/app/api/helpers";
import { useStaffToast } from "../../useStaffToast";
import { useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { describeFailure, isRefusal } from "../../failures";
import { describeOwnedTurnedOn } from "../../helpers";
import { refreshAccess } from "../../refresh";
import { useSending } from "../../useSending";
import { useAddressCheck } from "../AddressCheck/useAddressCheck";

interface Args {
  initialEmail?: string;
  onClose: () => void;
}

export function useTurnOn({ initialEmail, onClose }: Args) {
  const { toast } = useStaffToast();
  const queryClient = useQueryClient();
  const { isSending, send } = useSending();
  const { mutateAsync } = usePutAdminEnableOrganizationAccess();
  const check = useAddressCheck([], initialEmail);
  const [reason, setReason] = useState("");
  const [error, setError] = useState<string | null>(null);
  // When a try got no answer, so that only a later look says what came of it.
  const [unansweredAt, setUnansweredAt] = useState(0);
  const user = check.isKnown ? (check.account?.user ?? null) : null;
  // Turning it on again changes nothing: the server keeps the first reason. So
  // it waits until this is known, and from now, not from an earlier look.
  const statusQuery = useGetAdminGetOrganizationAccess(user?.id ?? "", {
    query: {
      select: okData,
      enabled: user !== null,
      staleTime: 0,
      retry: 1,
    },
  });
  const isOnAlready = !!statusQuery.data?.grant;
  const isStatusKnown =
    statusQuery.isSuccess &&
    statusQuery.isFetchedAfterMount &&
    statusQuery.dataUpdatedAt >= unansweredAt;

  const canTurnOn = isStatusKnown && !isOnAlready && reason.trim() !== "";

  function turnOn() {
    if (!user || !canTurnOn) return;
    void send(async () => {
      setError(null);
      try {
        const status = okData(
          await mutateAsync({
            userId: user.id,
            data: { note: reason.trim() },
          }),
        );
        toast({
          title: `Organizations are on for ${user.email}`,
          description: describeOwnedTurnedOn(status?.owned_organizations ?? []),
          variant: "success",
        });
        onClose();
      } catch (turnError) {
        if (!isRefusal(turnError)) setUnansweredAt(Date.now());
        setError(
          describeFailure(
            turnError,
            `No answer came, so it isn't known whether organizations are on for ${user.email}. Check the address again.`,
          ),
        );
      } finally {
        refreshAccess(queryClient);
      }
    });
  }

  return {
    check: {
      ...check,
      change: (value: string) => {
        check.change(value);
        setError(null);
      },
    },
    user,
    isOnAlready,
    isStatusFailed: user !== null && statusQuery.isError,
    loadStatusAgain: () => void statusQuery.refetch(),
    reason,
    setReason,
    canTurnOn,
    // Known by now to be on: what came of the try is said by that.
    error: isStatusKnown && isOnAlready ? null : error,
    isSending,
    turnOn,
  };
}
