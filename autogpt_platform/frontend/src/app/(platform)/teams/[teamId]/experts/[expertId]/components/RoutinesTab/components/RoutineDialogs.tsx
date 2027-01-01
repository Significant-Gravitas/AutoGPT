import type { RoutineManaging } from "../useRoutineManaging";
import type { useRoutinesTab } from "../useRoutinesTab";
import type { GoneRoutine } from "../useGoneRoutine";
import { RemoveDialog } from "./RemoveDialog";
import { RoutineForm } from "./RoutineForm";
import { SwitchOnDialog } from "./SwitchOnDialog";

interface Props {
  tab: ReturnType<typeof useRoutinesTab>;
  managing: RoutineManaging;
  gone: GoneRoutine;
  expertName: string;
  offReason: string | null;
}

/** The one dialog that is open, if any, but for a new notice: that is the page's. */
export function RoutineDialogs({
  tab,
  managing,
  gone,
  expertName,
  offReason,
}: Props) {
  const { dialog, requests } = managing;
  if (!dialog || dialog.kind === "new-notice") return null;
  const close = () => managing.closeDialog(dialog);
  const isGone = dialog.kind !== "add" && gone.shown?.routine.id === dialog.id;
  const shown =
    dialog.kind === "add" ? null : isGone ? gone.shown : tab.find(dialog.id);

  if (dialog.kind === "add" || (dialog.kind === "change" && shown)) {
    return (
      <RoutineForm
        key={shown?.routine.id}
        shown={shown}
        isGone={isGone}
        expertName={expertName}
        zone={tab.zone}
        offReason={offReason}
        requests={requests}
        onClose={isGone ? gone.leave : close}
        onGone={gone.sayAndLeave}
        onAdded={(routine) => managing.askAfterAdding(dialog, routine)}
        onNewNotice={(routine, notice) =>
          managing.showNewNotice(dialog, routine, notice)
        }
      />
    );
  }
  if (!shown) return null;
  if (dialog.kind === "remove") {
    return (
      <RemoveDialog
        shown={shown}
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
