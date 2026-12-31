import { RetryNotice } from "@/features/files/components/RetryNotice";
import { OTTO_NAME } from "@/lib/otto";

import { ADD_ROUTINE_TEXT } from "../routineHelpers";
import { useExpertRoutines } from "../useExpertRoutines";
import { ActivityEmptyState } from "./ActivityEmptyState";
import { RoutineSheet } from "./RoutineSheet";
import { RoutinesSection } from "./RoutinesSection";

interface Props {
  isOpen: boolean;
  /** Puts text in the chat's composer and closes the panel. */
  onCompose: (text: string) => void;
}

/** The Activity tab in a chat with Otto: Otto's own routines. */
export function OttoRoutines({ isOpen, onCompose }: Props) {
  const routines = useExpertRoutines({ expertID: null, isOpen, onCompose });

  function handleAdd() {
    onCompose(ADD_ROUTINE_TEXT);
  }

  if (routines.isUnavailable) {
    return <ActivityEmptyState description="Routines for Otto aren't available yet." />;
  }
  if (routines.hasFailed) {
    return <RetryNotice message="Couldn't load your routines." onRetry={routines.retry} />;
  }
  if (!routines.isLoading && routines.rows.length === 0) {
    return (
      <ActivityEmptyState
        description="Give Otto work to do on a schedule and it shows up here."
        onAdd={handleAdd}
      />
    );
  }

  return (
    <>
      <RoutinesSection
        expertName={OTTO_NAME}
        isLoading={routines.isLoading}
        rows={routines.rows}
        error={routines.openRow ? null : routines.error}
        onOpen={routines.open}
        onSetEnabled={routines.setEnabled}
        onRemove={routines.remove}
        onAdd={handleAdd}
      />
      {routines.openRow ? (
        <RoutineSheet
          expertID={null}
          row={routines.openRow}
          isRemoving={routines.isRemoving}
          error={routines.error}
          onClose={routines.close}
          onRemove={routines.remove}
          onCompose={onCompose}
        />
      ) : null}
    </>
  );
}
