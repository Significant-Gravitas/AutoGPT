import { Add01Icon } from "@hugeicons/core-free-icons";
import { Pressable, Text, View } from "react-native";

import { Button } from "@/components/Button";
import { Icon } from "@/components/Icon";
import type { Routine } from "@/lib/api/routines";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import type { RoutineRow as Row } from "../routineHelpers";
import { ActivityRow } from "./ActivityRow";
import { ActivitySection } from "./ActivitySection";
import { RoutineRow } from "./RoutineRow";

interface Props {
  expertName: string;
  isLoading: boolean;
  isLargeTitle?: boolean;
  rows: Row[];
  error: string | null;
  onOpen: (id: string) => void;
  onSetEnabled: (routine: Routine, on: boolean) => void;
  onRemove: (routine: Routine) => void;
  onAdd: () => void;
}

export function RoutinesSection({
  expertName,
  isLoading,
  isLargeTitle,
  rows,
  error,
  onOpen,
  onSetEnabled,
  onRemove,
  onAdd,
}: Props) {
  const styles = useStyles();
  const hasRows = rows.length > 0;

  return (
    <View style={styles.section}>
      <ActivitySection
        title="Routines"
        isLoading={isLoading}
        isLargeTitle={isLargeTitle}
        action={!isLoading && hasRows ? <AddRoutineButton onPress={onAdd} /> : null}
      >
        {rows.map((row) => (
          <RoutineRow
            key={row.routine.id}
            row={row}
            onOpen={onOpen}
            onSetEnabled={onSetEnabled}
            onRemove={onRemove}
          />
        ))}
        {hasRows ? null : (
          <ActivityRow
            title="No routines yet"
            detail={`Give ${expertName} work to do on a schedule.`}
            trailing={
              <Button
                label="Add"
                onPress={onAdd}
                variant="secondary"
                size="small"
                accessibilityLabel="Add routine"
              />
            }
          />
        )}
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

function AddRoutineButton({ onPress }: AddProps) {
  const styles = useStyles();
  const colors = useColors();

  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel="Add routine"
      hitSlop={spacing.sm}
      onPress={onPress}
      style={({ pressed }) => [styles.add, pressed && styles.pressed]}
    >
      <Icon icon={Add01Icon} size={15} color={colors.text} />
      <Text style={styles.addLabel}>Add</Text>
    </Pressable>
  );
}

const useStyles = createStyles((colors) => ({
  section: { gap: spacing.sm },
  add: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
    // Room for a finger that the title's line doesn't grow by.
    paddingVertical: spacing.sm,
    marginVertical: -spacing.sm,
  },
  pressed: { opacity: 0.6 },
  addLabel: { ...type.small, fontWeight: "600", color: colors.text },
  error: { ...type.small, color: colors.error, paddingHorizontal: spacing.md },
}));
