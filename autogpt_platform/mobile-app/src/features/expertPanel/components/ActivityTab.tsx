import { Text, View } from "react-native";

import { Button } from "@/components/Button";
import { createStyles, spacing, type } from "@/lib/theme";

import { ADD_ROUTINE_TEXT } from "../routineHelpers";
import { useExpertActivity } from "../useExpertActivity";
import { useExpertRoutines } from "../useExpertRoutines";
import { ActivityEmptyState } from "./ActivityEmptyState";
import { ComputerSection } from "./ComputerSection";
import { RecentSection } from "./RecentSection";
import { RoutineSheet } from "./RoutineSheet";
import { RoutinesSection } from "./RoutinesSection";
import { UpcomingSection } from "./UpcomingSection";

interface Props {
  expertID: string;
  expertName: string;
  isOpen: boolean;
  /** Puts text in the chat's composer and closes the panel. */
  onCompose: (text: string) => void;
}

export function ActivityTab({ expertID, expertName, isOpen, onCompose }: Props) {
  const { upcoming, recent, computer, hasFailed, retryFailed } = useExpertActivity(
    expertID,
    isOpen,
  );
  const routines = useExpertRoutines({ expertID, isOpen, onCompose });
  const styles = useStyles();
  const sections = [upcoming, recent, computer];
  const hasRoutines = routines.isLoading || routines.rows.length > 0;
  const isEmpty =
    !hasRoutines && sections.every((section) => !section.isLoading && !section.isShown);
  const anyFailed = hasFailed || routines.hasFailed;

  function handleAdd() {
    onCompose(ADD_ROUTINE_TEXT);
  }

  function handleRetry() {
    retryFailed();
    if (routines.hasFailed) void routines.retry();
  }

  if (isEmpty && !anyFailed) {
    return (
      <View style={styles.tab}>
        <ActivityEmptyState expertName={expertName} />
        <View style={styles.center}>
          <Button label="Add routine" onPress={handleAdd} variant="secondary" size="small" />
        </View>
      </View>
    );
  }

  return (
    <View style={styles.tab}>
      {routines.hasFailed ? null : (
        <RoutinesSection
          expertName={expertName}
          isLoading={routines.isLoading}
          rows={routines.rows}
          error={routines.openRow ? null : routines.error}
          onOpen={routines.open}
          onSetEnabled={routines.setEnabled}
          onRemove={routines.remove}
          onAdd={handleAdd}
        />
      )}
      {upcoming.isLoading || upcoming.isShown ? (
        <UpcomingSection
          isLoading={upcoming.isLoading}
          schedules={upcoming.schedules}
          hiddenCount={upcoming.hiddenCount}
          onShowMore={upcoming.showMore}
          isPaused={upcoming.isPaused}
          onResume={upcoming.resume}
          isResuming={upcoming.isResuming}
          resumeError={upcoming.resumeError}
        />
      ) : null}
      {recent.isLoading || recent.isShown ? (
        <RecentSection isLoading={recent.isLoading} runs={recent.runs} />
      ) : null}
      {computer.isLoading || computer.isShown ? (
        <ComputerSection
          isLoading={computer.isLoading}
          expertID={expertID}
          expertName={expertName}
          state={computer.state}
          canWatch={computer.canWatch}
        />
      ) : null}
      {anyFailed ? (
        <View style={styles.failed}>
          <Text style={styles.failedText}>
            {isEmpty ? "Couldn't load this activity." : "Some activity didn't load."}
          </Text>
          <Button label="Try again" onPress={handleRetry} variant="secondary" size="small" />
        </View>
      ) : null}
      {routines.openRow ? (
        <RoutineSheet
          expertID={expertID}
          row={routines.openRow}
          isRemoving={routines.isRemoving}
          error={routines.error}
          onClose={routines.close}
          onRemove={routines.remove}
          onCompose={onCompose}
        />
      ) : null}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  tab: { gap: spacing.xl },
  center: { alignItems: "center" },
  failed: { alignItems: "flex-start", gap: spacing.sm },
  failedText: { ...type.small, color: colors.textSecondary },
}));
