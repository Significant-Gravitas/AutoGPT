"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { getBuyerMessage } from "./message";

/** The message staff send the buyer themselves, as AutoGPT emails nobody. */
export function useCopyMessage(setup: PendingCustomerSetup) {
  const { toast } = useToast();
  const { user } = useAuth();
  const message = getBuyerMessage(setup, user);

  async function copy() {
    if (!message) return;
    try {
      await navigator.clipboard.writeText(message);
    } catch {
      toast({ title: "Couldn't copy the message", variant: "destructive" });
      return;
    }
    toast({
      title: `Copied the message for ${setup.email}`,
      variant: "success",
    });
  }

  return { message, copy };
}
