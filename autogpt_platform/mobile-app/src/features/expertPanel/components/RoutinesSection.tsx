import { Add01Icon } from "@hugeicons/core-free-icons";
import { Pressable, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import type { Routine } from "@/lib/api/routines";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import type { RoutineRow as Row } from "../routineHelpers";
import { ActivitySection } from "./ActivitySection";
import { RoutineRow } from "./RoutineRow";

interface Props {
  isLoading: boolean;
  rows: Row[];
  error: string | null;
  onOpen: (id: string) => void;
  onSetEnabled: (routine: Routine, on: boolean) => void;
  onRemove: (routine: Routine) => void;
  onAdd: () => void;
}

export function RoutinesSection({
  isLoading,
  rows,
  error,
  onOpen,
  onSetEnabled,
  onRemove,
  onAdd,
}: Props) {
  const styles = useStyles();

  return (
    <View style={styles.section}>
      <ActivitySection title="Routines" isLoading={isLoading}>
        {rows.map((row) => (
          <RoutineRow
            key={row.routine.id}
            row={row}
            onOpen={onOpen}
            onSetEnabled={onSetEnabled}
            onRemove={onRemove}
          />
        ))}
        <AddRoutineRow onPress={onAdd} />
      </ActivitySection>
      {error ? (
        <Text accessibilityLiveRegion="polite" style={styles.error}>
          {error}
        </Text>
      ) : null}
    </View>
  );
}

interface AddProps {
  onPress: () => void;
}

function AddRoutineRow({ onPress }: AddProps) {
  const styles = useStyles();
  const colors = useColors();

  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      style={({ pressed }) => [styles.add, pressed && styles.pressed]}
    >
      <Icon icon={Add01Icon} size={20} color={colors.textSecondary} />
      <Text style={styles.addLabel}>Add routine</Text>
    </Pressable>
  );
}

const useStyles = createStyles((colors) => ({
  section: { gap: spacing.sm },
  add: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    paddingHorizontal: spacing.md,
    minHeight: 52,
  },
  pressed: { backgroundColor: colors.surfacePressed },
  addLabel: { ...type.label, color: colors.textSecondary },
  error: { ...type.small, color: colors.error, paddingHorizontal: spacing.md },
}));
