import type { RoutineManaging } from "../useRoutineManaging";
import type { useRoutinesTab } from "../useRoutinesTab";
import { RemoveDialog } from "./RemoveDialog";
import { RoutineForm } from "./RoutineForm";
import { SwitchOnDialog } from "./SwitchOnDialog";

interface Props {
  tab: ReturnType<typeof useRoutinesTab>;
  managing: RoutineManaging;
  expertName: string;
  offReason: string | null;
}

/** The one dialog that is open, if any, but for a new notice: that is the page's. */
export function RoutineDialogs({
  tab,
  managing,
  expertName,
  offReason,
}: Props) {
  const { dialog, requests } = managing;
  if (!dialog || dialog.kind === "new-notice") return null;
  const close = () => managing.closeDialog(dialog);
  const shown = dialog.kind === "add" ? null : tab.find(dialog.id);

  if (dialog.kind === "add" || (dialog.kind === "change" && shown)) {
    return (
      <RoutineForm
        key={shown?.routine.id}
        shown={shown}
        expertName={expertName}
        zone={tab.zone}
        offReason={offReason}
        requests={requests}
        onClose={close}
        onAdded={(routine) => managing.askAfterAdding(dialog, routine)}
        onNewNotice={(routine, notice) =>
          managing.showNewNotice(dialog, routine, notice)
        }
      />
    );
  }
  // Somebody else removed it meanwhile.
  if (!shown) return null;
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
      zone={tab.zone}
      offReason={offReason}
      requests={requests}
      onClose={close}
      onNewNotice={(routine, notice) =>
        managing.showNewNotice(dialog, routine, notice)
      }
    />
  );
}
