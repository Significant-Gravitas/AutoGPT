"use client";

import { useEffect, useRef, useState } from "react";

import { useGetV1ListProviders } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";

import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import { JUST_YOU, type ConnectOwner } from "./owner/ConnectOwner";
import {
  sayStillYours,
  useGiveNewConnection,
} from "./owner/useGiveNewConnection";
import {
  filterConnectableProviders,
  popularProviders,
  sortByPopularity,
  toConnectableProviders,
  withoutProviders,
  type ConnectableProvider,
} from "./helpers";

interface Args {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onConnected?: (credential: CredentialsMetaResponse) => void;
  initialProviderId?: string | null;
  /** Opens with the service search already filled in. */
  initialQuery?: string;
  askWhose?: { orgID: string; preset: ConnectOwner | null };
  onGiven?: (credential: CredentialsMetaResponse, owner: ConnectOwner) => void;
}

export function useConnectServiceDialog({
  open,
  onOpenChange,
  onConnected,
  initialProviderId,
  initialQuery,
  askWhose,
  onGiven,
}: Args) {
  const [query, setQuery] = useState("");
  const debouncedQuery = useDebouncedValue(query, 250);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [direction, setDirection] = useState<1 | -1>(1);
  // Until somebody else is chosen, whoever the page it opens from is about.
  // Read when the connection is there: it can change while a sign-in window
  // is open, and what the form says then counts.
  const chosenOwner = useRef<ConnectOwner | null>(null);
  const giveNewConnection = useGiveNewConnection({
    orgID: askWhose?.orgID ?? null,
    isOpen: open,
  });

  const providersQuery = useGetV1ListProviders({
    query: {
      enabled: open,
      select: (response) => (response.status === 200 ? response.data : []),
    },
  });

  useEffect(() => {
    if (open) {
      setSelectedId(initialProviderId ?? null);
      setQuery(initialQuery ?? "");
      chosenOwner.current = null;
    } else {
      setQuery("");
      setSelectedId(null);
      setDirection(1);
    }
  }, [open, initialProviderId, initialQuery]);

  // The search it opens with filters at once; only typing waits on the
  // debounce, so the full list never flashes before the filtered one.
  const filterQuery =
    initialQuery && query === initialQuery ? query : debouncedQuery;
  const allProviders = toConnectableProviders(providersQuery.data ?? []);
  const isSearching = filterQuery.trim().length > 0;
  const popular = isSearching ? [] : popularProviders(allProviders);
  const providers = isSearching
    ? sortByPopularity(filterConnectableProviders(allProviders, filterQuery))
    : sortByPopularity(withoutProviders(allProviders, popular));

  const selectedProvider: ConnectableProvider | null = selectedId
    ? (allProviders.find((p) => p.id === selectedId) ?? null)
    : null;

  const view: "list" | "detail" = selectedProvider ? "detail" : "list";

  function handleSelect(providerId: string) {
    setDirection(1);
    chosenOwner.current = null;
    setSelectedId(providerId);
  }

  function handleBack() {
    setDirection(-1);
    setSelectedId(null);
  }

  // Report the credential this dialog created before closing, so callers act
  // on the one they asked for rather than on whatever else appeared meanwhile.
  function handleSuccess(credential?: CredentialsMetaResponse) {
    const owner = chosenOwner.current ?? askWhose?.preset ?? JUST_YOU;
    if (!askWhose || owner.kind === "you") {
      if (credential) onConnected?.(credential);
    } else if (credential) {
      void giveNewConnection({
        credential,
        orgID: askWhose.orgID,
        owner,
        onGiven,
      });
    } else {
      sayStillYours();
    }
    onOpenChange(false);
  }

  return {
    query,
    setQuery,
    providers,
    popular,
    isLoading: providersQuery.isLoading,
    isError: providersQuery.isError,
    error: providersQuery.error,
    refetch: providersQuery.refetch,
    view,
    direction,
    selectedProvider,
    handleSelect,
    handleBack,
    handleSuccess,
    setOwner: (owner: ConnectOwner) => {
      chosenOwner.current = owner;
    },
  };
}
