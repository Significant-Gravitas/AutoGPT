"use client";

import { useToast } from "@/components/molecules/Toast/use-toast";

/** Copies the message staff send the buyer themselves, as AutoGPT emails
 * nobody. */
export function useCopyMessage() {
  const { toast } = useToast();

  return async function copyMessage(message: string, email: string) {
    try {
      await navigator.clipboard.writeText(message);
    } catch {
      toast({ title: "Couldn't copy the message", variant: "destructive" });
      return;
    }
    toast({ title: `Copied the message for ${email}`, variant: "success" });
  };
}
