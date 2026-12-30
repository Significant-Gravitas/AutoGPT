import { BookOpen01Icon } from "@hugeicons/core-free-icons";
import { StyleSheet, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import type { StarterSkill } from "@/lib/api/experts";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

interface Props {
  skills: StarterSkill[];
}

export function StarterSkills({ skills }: Props) {
  const styles = useStyles();
  const colors = useColors();
  if (skills.length === 0) return null;

  return (
    <View style={styles.section}>
      <Text style={styles.label}>Starts with these skills</Text>
      <View style={styles.card}>
        {skills.map((skill, index) => (
          <View key={skill.slug} style={[styles.row, index > 0 && styles.divider]}>
            <Icon icon={BookOpen01Icon} size={18} color={colors.textSecondary} />
            <View style={styles.text}>
              <Text style={styles.title}>{skill.title}</Text>
              {skill.description ? (
                <Text numberOfLines={2} style={styles.description}>
                  {skill.description}
                </Text>
              ) : null}
            </View>
          </View>
        ))}
      </View>
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  section: { gap: spacing.sm },
  label: { ...type.small, color: colors.textSecondary },
  card: {
    borderRadius: radius.md,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.border,
    backgroundColor: colors.surface,
  },
  row: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: spacing.md,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
  },
  divider: { borderTopWidth: StyleSheet.hairlineWidth, borderTopColor: colors.border },
  text: { flex: 1, minWidth: 0, gap: 2 },
  title: { ...type.label, color: colors.text },
  description: { ...type.small, color: colors.textSecondary },
}));
