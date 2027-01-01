"use client";

import { ConnectServiceDialog } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/ConnectServiceDialog";

import { GiveConnectionDialog } from "./GiveConnectionDialog";
import { entryToConnect } from "./helpers";
import { sayGivenAway, type useGiveAway } from "./useGiveAway";

interface Props {
  orgID: string;
  giveAway: ReturnType<typeof useGiveAway>;
}

export function GiveAwayDialogs({ orgID, giveAway }: Props) {
  const { connection, step, setStep, openings, receiver, signInInstead } =
    giveAway;
  if (!connection) return null;
  return (
    <>
      <GiveConnectionDialog
        key={openings}
        orgID={orgID}
        connection={connection}
        preset={null}
        isOpen={step === "give"}
        onClose={() => setStep(null)}
        onGiven={sayGivenAway}
        onSignInInstead={signInInstead}
      />
      <ConnectServiceDialog
        open={step === "sign-in"}
        onOpenChange={(open) => setStep(open ? "sign-in" : null)}
        initialProviderId={entryToConnect(connection)}
        askWhose={{ orgID, preset: receiver }}
      />
    </>
  );
}
