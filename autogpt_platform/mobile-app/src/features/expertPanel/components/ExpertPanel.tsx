import { Toast } from "@/components/Toast";
import { useToast } from "@/components/useToast";
import { ExpertConnections } from "@/features/connections/components/ExpertConnections/ExpertConnections";
import { FileLibrary } from "@/features/files/components/FileLibrary";

import { ActivityTab } from "./ActivityTab";
import { NotificationsButton } from "./NotificationsButton";
import { PanelLayout } from "./PanelLayout";
import type { PanelTab } from "./PanelTabs";

interface Props {
  sessionID: string;
  expertID: string;
  name: string;
  role: string | null;
  avatar: string | number | null;
  tint: string | null;
  isOpen: boolean;
  onClose: () => void;
  /** Puts text in the chat's composer and closes the panel. */
  onCompose: (text: string) => void;
}

/** The panel in an expert's chat: who they are, what they do, their files and connections. */
export function ExpertPanel({
  sessionID,
  expertID,
  name,
  role,
  avatar,
  tint,
  isOpen,
  onClose,
  onCompose,
}: Props) {
  const { toast, show } = useToast();

  function renderTab(tab: PanelTab) {
    if (tab === "activity") {
      return (
        <ActivityTab
          expertID={expertID}
          expertName={name}
          isOpen={isOpen}
          onCompose={onCompose}
        />
      );
    }
    if (tab === "library") {
      return (
        <FileLibrary sessionID={sessionID} expert={{ id: expertID, name }} isOpen={isOpen} />
      );
    }
    return (
      <ExpertConnections
        sessionID={sessionID}
        expertID={expertID}
        expertName={name}
        isOpen={isOpen}
      />
    );
  }

  return (
    <PanelLayout
      sessionID={sessionID}
      expertID={expertID}
      name={name}
      role={role}
      avatar={avatar}
      tint={tint}
      notifications={
        <NotificationsButton
          expertID={expertID}
          expertName={name}
          isOpen={isOpen}
          onToast={show}
        />
      }
      toast={toast ? <Toast toast={toast} /> : null}
      onClose={onClose}
      renderTab={renderTab}
    />
  );
}
