import { Delete02Icon } from "@hugeicons/core-free-icons";
import { Pressable, Text, View } from "react-native";
import Swipeable from "react-native-gesture-handler/ReanimatedSwipeable";

import { Icon } from "@/components/Icon";
import { Switch } from "@/components/Switch";
import type { Routine } from "@/lib/api/routines";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import type { RoutineRow as Row } from "../routineHelpers";

interface Props {
  row: Row;
  onOpen: (id: string) => void;
  onSetEnabled: (routine: Routine, on: boolean) => void;
  onRemove: (routine: Routine) => void;
}

/** Tap for its details; switch it on or off; swipe left to delete it. */
export function RoutineRow({ row, onOpen, onSetEnabled, onRemove }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const { routine } = row;

  function handleOpen() {
    onOpen(routine.id);
  }

  function handleSwitch(on: boolean) {
    onSetEnabled(routine, on);
  }

  function handleRemove() {
    onRemove(routine);
  }

  function renderDelete() {
    return (
      <Pressable
        accessibilityRole="button"
        accessibilityLabel={`Delete ${routine.title}`}
        onPress={handleRemove}
        style={({ pressed }) => [styles.delete, pressed && styles.deletePressed]}
      >
        <Icon icon={Delete02Icon} size={20} color={colors.onBrand} />
        <Text style={styles.deleteLabel}>Delete</Text>
      </Pressable>
    );
  }

  return (
    <Swipeable
      friction={2}
      rightThreshold={40}
      overshootRight={false}
      renderRightActions={renderDelete}
    >
      <View style={styles.row}>
        <Pressable
          accessibilityRole="button"
          accessibilityHint="Shows its details and recent runs"
          onPress={handleOpen}
          style={({ pressed }) => [styles.text, pressed && styles.pressed]}
        >
          <Text numberOfLines={1} style={styles.title}>
            {routine.title}
          </Text>
          <Text
            numberOfLines={1}
            style={[styles.detail, row.pausedSummary ? styles.paused : null]}
          >
            {row.detail}
          </Text>
        </Pressable>
        <Switch
          value={routine.enabled}
          onValueChange={handleSwitch}
          accessibilityLabel={routine.title}
        />
      </View>
    </Swipeable>
  );
}

const useStyles = createStyles((colors) => ({
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingRight: spacing.md,
    minHeight: 60,
    backgroundColor: colors.panelCard,
  },
  text: {
    flex: 1,
    gap: 2,
    paddingLeft: spacing.md,
    paddingVertical: spacing.md,
  },
  pressed: { opacity: 0.6 },
  title: { ...type.label, color: colors.text },
  detail: { ...type.small, color: colors.textTertiary },
  paused: { color: colors.error },
  delete: {
    width: 88,
    alignItems: "center",
    justifyContent: "center",
    gap: 2,
    backgroundColor: colors.error,
  },
  deletePressed: { opacity: 0.8 },
  deleteLabel: { ...type.small, fontWeight: "600", color: colors.onBrand },
}));
