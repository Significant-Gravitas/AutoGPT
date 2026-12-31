"use client";

import { useQuery } from "@tanstack/react-query";
import { checkAddress } from "./checkAddress";

/** What is known now of the account with *address*: never an older answer. */
export function useCheckedAccount(address: string | null) {
  return useQuery({
    queryKey: ["admin", "address-check", address],
    queryFn: () => checkAddress(address!),
    enabled: address !== null,
    retry: false,
    staleTime: 0,
    gcTime: 0,
    refetchOnWindowFocus: false,
  });
}
