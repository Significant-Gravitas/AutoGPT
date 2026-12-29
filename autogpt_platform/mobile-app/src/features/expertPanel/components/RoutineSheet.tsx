import { Delete02Icon, PencilEdit02Icon } from "@hugeicons/core-free-icons";
import { router } from "expo-router";
import { ActivityIndicator, StyleSheet, Text, View } from "react-native";

import { Button } from "@/components/Button";
import { BottomSheet } from "@/features/connections/components/BottomSheet";
import type { Routine } from "@/lib/api/routines";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import { editRoutineText, needsAnswers, type RoutineRow } from "../routineHelpers";
import { useRoutineRuns } from "../useRoutineRuns";
import { RoutineRunRow } from "./RoutineRunRow";

interface Props {
  /** Null for one of Otto's. */
  expertID: string | null;
  row: RoutineRow;
  isRemoving: boolean;
  error: string | null;
  onClose: () => void;
  onRemove: (routine: Routine) => void;
  onCompose: (text: string) => void;
}

/** A routine's details and its recent runs. Mounted only while open. */
export function RoutineSheet({
  expertID,
  row,
  isRemoving,
  error,
  onClose,
  onRemove,
  onCompose,
}: Props) {
  const { routine } = row;
  const history = useRoutineRuns(expertID, routine.id);
  const styles = useStyles();
  const colors = useColors();

  function handleEdit() {
    onClose();
    onCompose(editRoutineText(routine));
  }

  function handleRemove() {
    onRemove(routine);
  }

  function handleOpenChat(sessionID: string) {
    onClose();
    router.push(`/chat/${sessionID}`);
  }

  function renderRuns() {
    if (history.isLoading) {
      return <ActivityIndicator style={styles.loading} color={colors.textTertiary} />;
    }
    if (history.hasFailed) {
      return (
        <View style={styles.notice}>
          <Text style={styles.muted}>{"Couldn't load its runs."}</Text>
          <Button label="Try again" onPress={history.retry} variant="secondary" size="small" />
        </View>
      );
    }
    if (history.runs.length === 0) {
      return <Text style={styles.muted}>No runs yet.</Text>;
    }
    return (
      <View style={styles.card}>
        {history.runs.map((run, index) => (
          <View key={run.turn_id} style={index > 0 ? styles.divided : null}>
            <RoutineRunRow run={run} onOpenChat={handleOpenChat} />
          </View>
        ))}
      </View>
    );
  }

  return (
    <BottomSheet isOpen onClose={onClose}>
      <View style={styles.body}>
        <View style={styles.header}>
          <Text accessibilityRole="header" style={styles.heading}>
            {routine.title}
          </Text>
          <Text style={[styles.muted, row.pausedSummary ? styles.error : null]}>
            {`${row.detail} · ${row.cadence}`}
          </Text>
        </View>
        {row.pausedSummary ? (
          <View style={styles.notice}>
            <Button
              label="Resume"
              onPress={history.resume}
              variant="secondary"
              size="small"
              isLoading={history.isResuming}
            />
            {history.resumeError ? (
              <Text style={styles.error}>{history.resumeError}</Text>
            ) : null}
          </View>
        ) : null}
        <Text style={styles.prompt}>{routine.prompt}</Text>
        {needsAnswers(routine) ? (
          <Text style={styles.muted}>
            {`Before it can run, it needs to know: ${routine.asks.join("; ")}`}
          </Text>
        ) : null}
        <Text accessibilityRole="header" style={styles.subheading}>
          Recent runs
        </Text>
        {renderRuns()}
        {error ? (
          <Text accessibilityLiveRegion="polite" style={styles.error}>
            {error}
          </Text>
        ) : null}
        <View style={styles.actions}>
          <Button
            label="Edit routine"
            onPress={handleEdit}
            variant="secondary"
            leadingIcon={PencilEdit02Icon}
            fullWidth
          />
          <Button
            label="Delete routine"
            onPress={handleRemove}
            variant="destructive"
            leadingIcon={Delete02Icon}
            isLoading={isRemoving}
            fullWidth
          />
        </View>
      </View>
    </BottomSheet>
  );
}

const useStyles = createStyles((colors) => ({
  body: { gap: spacing.md },
  header: { gap: spacing.xs },
  heading: { ...type.heading, color: colors.text },
  subheading: { ...type.label, color: colors.text, marginTop: spacing.sm },
  prompt: { ...type.body, color: colors.text },
  muted: { ...type.small, color: colors.textSecondary },
  error: { ...type.small, color: colors.error },
  loading: { paddingVertical: spacing.lg },
  notice: { alignItems: "flex-start", gap: spacing.sm },
  card: {
    overflow: "hidden",
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.background,
  },
  divided: { borderTopWidth: StyleSheet.hairlineWidth, borderTopColor: colors.panelDivider },
  actions: { gap: spacing.sm, marginTop: spacing.sm },
}));
