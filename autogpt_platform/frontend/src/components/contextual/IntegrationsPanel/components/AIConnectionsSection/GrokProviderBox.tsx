"use client";

import { useState } from "react";
import { ConnectServiceDialog } from "../ConnectServiceDialog/ConnectServiceDialog";
import { ProviderBox } from "./ProviderBox";

interface Props {
  offReason: string | null;
  onConnected: () => void;
}

export function GrokProviderBox({ offReason, onConnected }: Props) {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <>
      <ProviderBox
        name="Grok"
        logoSrc="/integrations/xai.webp"
        state="available"
        offReason={offReason}
        onClick={() => setIsOpen(true)}
      />
      {isOpen && (
        <ConnectServiceDialog
          open
          onOpenChange={setIsOpen}
          initialProviderId="xai"
          onConnected={onConnected}
        />
      )}
    </>
  );
}
