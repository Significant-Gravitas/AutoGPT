import type { RoutineManaging } from "../useRoutineManaging";
import type { useRoutinesTab } from "../useRoutinesTab";
import { NewNoticeDialog } from "./NewNoticeDialog";
import { RemoveDialog } from "./RemoveDialog";
import { RoutineForm } from "./RoutineForm";
import { SwitchOnDialog } from "./SwitchOnDialog";

interface Props {
  tab: ReturnType<typeof useRoutinesTab>;
  managing: RoutineManaging;
  expertName: string;
}

/** The one dialog that is open, if any. */
export function RoutineDialogs({ tab, managing, expertName }: Props) {
  const { dialog, requests, closeDialog } = managing;
  if (!dialog) return null;
  const shown = dialog.kind === "add" ? null : tab.find(dialog.id);

  if (dialog.kind === "add" || (dialog.kind === "change" && shown)) {
    return (
      <RoutineForm
        shown={shown}
        expertName={expertName}
        timeZone={tab.timeZone}
        requests={requests}
        onClose={closeDialog}
        onAdded={managing.switchOn}
        onNewNotice={managing.showNewNotice}
      />
    );
  }
  // Somebody else removed it meanwhile.
  if (!shown) return null;
  if (dialog.kind === "new-notice") {
    return (
      <NewNoticeDialog
        routine={shown.routine}
        notice={dialog.notice}
        requests={requests}
        onClose={closeDialog}
      />
    );
  }
  if (dialog.kind === "remove") {
    return (
      <RemoveDialog
        routine={shown.routine}
        expertName={expertName}
        requests={requests}
        onClose={closeDialog}
        onRemoved={() => {
          closeDialog();
          tab.closeRoutine();
        }}
      />
    );
  }
  return (
    <SwitchOnDialog
      key={dialog.id}
      shown={shown}
      expertName={expertName}
      connections={tab.connections}
      isConnectionsError={tab.isConnectionsError}
      isTakeOver={dialog.kind === "take-over"}
      timeZone={tab.timeZone}
      requests={requests}
      onClose={closeDialog}
      onNewNotice={(notice) => managing.showNewNotice(dialog.id, notice)}
    />
  );
}
