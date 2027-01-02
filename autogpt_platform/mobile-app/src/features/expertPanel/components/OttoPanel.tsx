import { YourConnections } from "@/features/connections/components/YourConnections/YourConnections";
import { FileLibrary } from "@/features/files/components/FileLibrary";
import { OTTO_AVATAR_URL, OTTO_NAME, OTTO_ROLE, OTTO_TINT } from "@/lib/otto";

import { OttoRoutines } from "./OttoRoutines";
import { PanelLayout } from "./PanelLayout";
import type { PanelTab } from "./PanelTabs";

interface Props {
  sessionID: string;
  isOpen: boolean;
  onClose: () => void;
  /** Puts text in the chat's composer and closes the panel. */
  onCompose: (text: string) => void;
}

/** The panel in a chat with Otto, laid out like an expert's. */
export function OttoPanel({ sessionID, isOpen, onClose, onCompose }: Props) {
  function renderTab(tab: PanelTab) {
    if (tab === "activity") return <OttoRoutines isOpen={isOpen} onCompose={onCompose} />;
    if (tab === "library") {
      return <FileLibrary sessionID={sessionID} expert={null} isOpen={isOpen} />;
    }
    return <YourConnections sessionID={sessionID} isOpen={isOpen} />;
  }

  return (
    <PanelLayout
      sessionID={sessionID}
      expertID={null}
      name={OTTO_NAME}
      role={OTTO_ROLE}
      avatar={OTTO_AVATAR_URL}
      tint={OTTO_TINT}
      onClose={onClose}
      renderTab={renderTab}
    />
  );
}
