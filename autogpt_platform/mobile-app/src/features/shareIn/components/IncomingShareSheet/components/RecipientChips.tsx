import type { ReactNode } from "react";
import { Pressable, ScrollView, Text } from "react-native";

import { ExpertAvatar } from "@/components/ExpertAvatar";
import { avatarSource, avatarTint } from "@/features/team/helpers";
import type { Expert } from "@/lib/api/experts";
import { OTTO_AVATAR_URL, OTTO_NAME, OTTO_TINT } from "@/lib/otto";
import { createStyles, radius, spacing, type } from "@/lib/theme";

const AVATAR_SIZE = 24;

interface Props {
  experts: Expert[];
  /** null is Otto. */
  selectedID: string | null;
  onSelect: (expertID: string | null) => void;
}

/** Who the share goes to: Otto first, then the team. */
export function RecipientChips({ experts, selectedID, onSelect }: Props) {
  const styles = useStyles();
  return (
    <ScrollView
      horizontal
      showsHorizontalScrollIndicator={false}
      keyboardShouldPersistTaps="handled"
      contentContainerStyle={styles.row}
    >
      <Chip
        name={OTTO_NAME}
        isSelected={selectedID === null}
        onPress={() => onSelect(null)}
        avatar={
          <ExpertAvatar
            name={OTTO_NAME}
            source={OTTO_AVATAR_URL}
            tint={OTTO_TINT}
            size={AVATAR_SIZE}
            inset
          />
        }
      />
      {experts.map((expert) => (
        <Chip
          key={expert.id}
          name={expert.name}
          isSelected={selectedID === expert.id}
          onPress={() => onSelect(expert.id)}
          avatar={
            <ExpertAvatar
              name={expert.name}
              source={avatarSource(expert)}
              tint={avatarTint(expert)}
              size={AVATAR_SIZE}
            />
          }
        />
      ))}
    </ScrollView>
  );
}

interface ChipProps {
  name: string;
  avatar: ReactNode;
  isSelected: boolean;
  onPress: () => void;
}

function Chip({ name, avatar, isSelected, onPress }: ChipProps) {
  const styles = useStyles();
  return (
    <Pressable
      accessibilityRole="radio"
      accessibilityLabel={name}
      accessibilityState={{ selected: isSelected, checked: isSelected }}
      onPress={onPress}
      style={({ pressed }) => [
        styles.chip,
        isSelected && styles.selected,
        pressed && styles.pressed,
      ]}
    >
      {avatar}
      <Text numberOfLines={1} style={styles.name}>
        {name}
      </Text>
    </Pressable>
  );
}

const useStyles = createStyles((colors) => ({
  row: { gap: spacing.sm },
  chip: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    height: 36,
    paddingLeft: 6,
    paddingRight: spacing.md,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.background,
  },
  selected: { borderColor: colors.text, backgroundColor: colors.surfaceRaised },
  pressed: { opacity: 0.6 },
  name: { ...type.label, maxWidth: 140, color: colors.text },
}));
