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
  const { dialog, requests } = managing;
  if (!dialog) return null;
  const close = () => managing.closeDialog(dialog);
  const shown = dialog.kind === "add" ? null : tab.find(dialog.id);

  if (dialog.kind === "add" || (dialog.kind === "change" && shown)) {
    return (
      <RoutineForm
        key={shown?.routine.id}
        shown={shown}
        expertName={expertName}
        timeZone={tab.timeZone}
        requests={requests}
        onClose={close}
        onAdded={(routine) => managing.askAfterAdding(dialog, routine)}
        onNewNotice={(id, notice) => managing.showNewNotice(dialog, id, notice)}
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
        onClose={close}
      />
    );
  }
  if (dialog.kind === "remove") {
    return (
      <RemoveDialog
        routine={shown.routine}
        expertName={expertName}
        requests={requests}
        onClose={close}
        onRemoved={() => {
          close();
          tab.closeRoutine(dialog.id);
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
      onClose={close}
      onNewNotice={(notice) =>
        managing.showNewNotice(dialog, dialog.id, notice)
      }
    />
  );
}
