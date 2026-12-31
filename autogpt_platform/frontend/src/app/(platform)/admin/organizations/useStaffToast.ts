"use client";

import {
  type ToastProps,
  useToast,
} from "@/components/molecules/Toast/use-toast";

/** Notices on the staff pages can name a customer's address, and they show
 * outside the parts that clicks and session replays leave out. */
export function useStaffToast() {
  const { toast } = useToast();

  return {
    toast: (notice: ToastProps) => toast({ ...notice, isPrivate: true }),
  };
}
