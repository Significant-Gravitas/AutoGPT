"use client";

import { useEffect, useRef, useState } from "react";

import { useGetV1ListProviders } from "@/app/api/__generated__/endpoints/integrations/integrations";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";

import { useDebouncedValue } from "@/hooks/useDebouncedValue";
import {
  JUST_YOU,
  type AskWhose,
  type ConnectOwner,
} from "./owner/ConnectOwner";
import {
  sayStillYours,
  useGiveNewConnection,
} from "./owner/useGiveNewConnection";
import {
  filterConnectableProviders,
  popularProviders,
  sortByPopularity,
  onlyBy,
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
  methods?: string[];
  askWhose?: AskWhose;
  onGiven?: (credential: CredentialsMetaResponse, owner: ConnectOwner) => void;
}

export function useConnectServiceDialog({
  open,
  onOpenChange,
  onConnected,
  initialProviderId,
  initialQuery,
  methods,
  askWhose,
  onGiven,
}: Args) {
  const [query, setQuery] = useState("");
  const debouncedQuery = useDebouncedValue(query, 250);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [direction, setDirection] = useState<1 | -1>(1);
  // Until somebody else is chosen, whoever the page it opens from is about.
  const [chosenOwner, setOwner] = useState<ConnectOwner | null>(null);
  const owner = chosenOwner ?? askWhose?.preset ?? JUST_YOU;
  const [running, setRunning] = useState(0);
  // What the person sees now. A connection that was being made meanwhile is
  // for whoever was chosen when it began, and only while that still stands.
  const [opening, setOpening] = useState(0);
  const orgID = askWhose?.orgID ?? null;
  const shown = useRef<{
    opening: number;
    ownerID: string;
    orgID: string | null;
  } | null>(null);
  useEffect(() => {
    shown.current = open ? { opening, ownerID: owner.id, orgID } : null;
    return () => {
      shown.current = null;
    };
  }, [open, opening, owner.id, orgID]);
  // What it opens with the next time, in place of what its page says.
  const signInAgain = useRef<{ provider: string; owner: ConnectOwner } | null>(
    null,
  );
  const { giveNewConnection, ownListRead, offer } = useGiveNewConnection({
    orgID,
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
      const again = signInAgain.current;
      signInAgain.current = null;
      setSelectedId(again?.provider ?? initialProviderId ?? null);
      setQuery(initialQuery ?? "");
      setOwner(again?.owner ?? null);
      setOpening((count) => count + 1);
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
  const allProviders = onlyBy(
    methods,
    toConnectableProviders(providersQuery.data ?? []),
  );
  const isSearching = filterQuery.trim().length > 0;
  const popular = isSearching ? [] : popularProviders(allProviders);
  const providers = isSearching
    ? sortByPopularity(filterConnectableProviders(allProviders, filterQuery))
    : sortByPopularity(withoutProviders(allProviders, popular));

  const selectedProvider: ConnectableProvider | null = selectedId
    ? (allProviders.find((p) => p.id === selectedId) ??
      // One that is listed with the service's own sign-in.
      allProviders.find((p) => p.searchTerms?.includes(selectedId)) ??
      null)
    : null;

  const view: "list" | "detail" = selectedProvider ? "detail" : "list";

  function handleSelect(providerId: string) {
    setDirection(1);
    setOwner(null);
    setSelectedId(providerId);
  }

  function handleBack() {
    setDirection(-1);
    setSelectedId(null);
  }

  // Report the credential this dialog created before closing, so callers act
  // on the one they asked for rather than on whatever else appeared meanwhile.
  function handleSuccess(credential?: CredentialsMetaResponse) {
    if (!askWhose || owner.kind === "you") {
      if (credential) onConnected?.(credential);
    } else if (
      shown.current?.opening !== opening ||
      shown.current.ownerID !== owner.id ||
      shown.current.orgID !== orgID
    ) {
      sayStillYours();
      return;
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
    // Not a dialog that was opened again meanwhile.
    if (shown.current?.opening === opening) onOpenChange(false);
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
    owner,
    setOwner,
    running,
    setRunning,
    ownListRead,
    offer,
    handleSignInInstead: (provider: string, owner: ConnectOwner) => {
      if (open) {
        setDirection(1);
        setSelectedId(provider);
        setOwner(owner);
        return;
      }
      signInAgain.current = { provider, owner };
      onOpenChange(true);
    },
  };
}
