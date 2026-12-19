import { AlertCircleIcon, Tick02Icon } from "@hugeicons/core-free-icons";
import { ActivityIndicator, Pressable, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import { relativeTime } from "@/features/team/helpers";
import type { RoutineRun } from "@/lib/api/routines";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import { RUN_LABELS } from "../routineHelpers";

interface Props {
  run: RoutineRun;
  onOpenChat: (sessionID: string) => void;
}

/** One run: its mark, Running, Succeeded or Failed, when, and why it failed. */
export function RoutineRunRow({ run, onOpenChat }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const when = relativeTime(run.ended_at ?? run.started_at);
  const sessionID = run.session_id;

  function renderMark() {
    if (run.status === "running") {
      return <ActivityIndicator size="small" color={colors.textTertiary} />;
    }
    if (run.status === "failed") {
      return <Icon icon={AlertCircleIcon} size={20} color={colors.error} />;
    }
    return <Icon icon={Tick02Icon} size={20} color={colors.success} />;
  }

  function handlePress() {
    if (sessionID) onOpenChat(sessionID);
  }

  return (
    <Pressable
      accessibilityRole={sessionID ? "button" : undefined}
      accessibilityHint={sessionID ? "Opens the chat it ran in" : undefined}
      disabled={!sessionID}
      onPress={handlePress}
      style={({ pressed }) => [styles.row, pressed && styles.pressed]}
    >
      <View style={styles.mark}>{renderMark()}</View>
      <View style={styles.text}>
        <View style={styles.headline}>
          <Text style={[styles.status, run.status === "failed" && styles.failed]}>
            {RUN_LABELS[run.status]}
          </Text>
          {when ? <Text style={styles.when}>{when}</Text> : null}
        </View>
        {run.reason ? <Text style={styles.reason}>{run.reason}</Text> : null}
      </View>
    </Pressable>
  );
}

const useStyles = createStyles((colors) => ({
  row: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: spacing.md,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
  },
  pressed: { backgroundColor: colors.surfacePressed },
  mark: { width: 20, alignItems: "center", paddingTop: 1 },
  text: { flex: 1, gap: 2 },
  headline: { flexDirection: "row", alignItems: "baseline", gap: spacing.sm },
  status: { ...type.label, color: colors.text },
  failed: { color: colors.error },
  when: { ...type.small, color: colors.textTertiary },
  reason: { ...type.small, color: colors.textSecondary },
}));
