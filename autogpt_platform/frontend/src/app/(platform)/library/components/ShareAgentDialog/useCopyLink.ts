"use client";

import { useState } from "react";

import { useToast } from "@/components/molecules/Toast/use-toast";

/** Copies a link to a page of the app, given its path. */
export function useCopyLink() {
  const { toast } = useToast();
  const [isCopied, setIsCopied] = useState(false);

  async function copyLink(href: string) {
    try {
      await navigator.clipboard.writeText(`${window.location.origin}${href}`);
      setIsCopied(true);
    } catch {
      toast({ title: "Couldn't copy link", variant: "destructive" });
    }
  }

  return { isCopied, copyLink };
}
