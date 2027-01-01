"use client";

import { useEffect, useRef, useState } from "react";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { Button } from "@/components/atoms/Button/Button";
import { whyItStays } from "@/components/contextual/SharedConnections/GiveConnection/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";

import type { ConnectOwner } from "./ConnectOwner";

export interface Giving {
  credential: CredentialsMetaResponse;
  orgID: string;
  owner: ConnectOwner;
  onGiven?: (credential: CredentialsMetaResponse, owner: ConnectOwner) => void;
}

interface Words {
  title: string;
  description: string;
  /** In its place where the connection can be given after all. */
  orGive: string;
}

/** Says that a connection stayed the person's own, with a way to give it: the
 *  dialog that says what that means, never at once. */
export function useOfferToGive() {
  const [offered, setOffered] = useState<Giving | null>(null);
  const [isOpen, setIsOpen] = useState(false);
  // A new key for each opening, so that a refusal isn't there the next time.
  const [openings, setOpenings] = useState(0);
  // The message outlives the page, and its button does nothing from then on.
  const takeButtonAway = useRef<(() => void) | null>(null);
  const isHere = useRef(false);
  useEffect(() => {
    isHere.current = true;
    return () => {
      isHere.current = false;
      takeButtonAway.current?.();
    };
  }, []);

  function sayTheirs(giving: Giving, { title, description, orGive }: Words) {
    takeButtonAway.current?.();
    takeButtonAway.current = null;
    const message = {
      title,
      variant: "destructive" as const,
      duration: Infinity,
      replaceKey: `still-theirs-${giving.credential.id}`,
    };
    // Also when it took until after the page was left to find out.
    if (!isHere.current || whyItStays(giving.credential)) {
      toast({ ...message, description });
      return;
    }
    const { dismiss } = toast({
      ...message,
      description: orGive,
      onDismiss: () => {
        takeButtonAway.current = null;
      },
      action: (
        <Button
          variant="secondary"
          size="small"
          onClick={(event) => {
            takeButtonAway.current = null;
            // The message gives focus back to the page as it loses it. Once the
            // dialog is open, that would close it.
            event.currentTarget.blur();
            dismiss();
            setOffered(giving);
            setOpenings((count) => count + 1);
            setIsOpen(true);
          }}
        >
          Give this one…
        </Button>
      ),
    });
    takeButtonAway.current = () => toast({ ...message, description });
  }

  return {
    sayTheirs,
    offer: { giving: offered, isOpen, openings, close: () => setIsOpen(false) },
  };
}
