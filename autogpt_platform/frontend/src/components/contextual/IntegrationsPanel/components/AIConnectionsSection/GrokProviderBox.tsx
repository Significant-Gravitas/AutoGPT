"use client";

import { useState } from "react";
import { ConnectServiceDialog } from "../ConnectServiceDialog/ConnectServiceDialog";
import { ProviderBox } from "./ProviderBox";

interface Props {
  onConnected: () => void;
}

export function GrokProviderBox({ onConnected }: Props) {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <>
      <ProviderBox
        name="Grok"
        logoSrc="/integrations/xai.webp"
        state="available"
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
