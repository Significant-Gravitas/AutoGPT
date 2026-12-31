import { StyleSheet, Text, View } from "react-native";

import { createStyles, radius, spacing, type } from "@/lib/theme";

import type { FieldRow } from "../../helpers";

interface Props {
  rows: FieldRow[];
}

export function FieldRows({ rows }: Props) {
  const styles = useStyles();
  if (rows.length === 0) return null;
  return (
    <View style={styles.box}>
      {rows.map((row, index) => (
        <View key={row.key} style={[styles.field, index > 0 && styles.divided]}>
          <Text style={styles.label}>{row.label}</Text>
          <Text selectable style={styles.value}>
            {row.value}
          </Text>
        </View>
      ))}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  box: {
    gap: spacing.sm,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.background,
  },
  field: { gap: 2 },
  label: { ...type.small, color: colors.textTertiary },
  value: { ...type.body, fontSize: 15, lineHeight: 21, color: colors.text },
  divided: {
    paddingTop: spacing.sm,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: colors.panelDivider,
  },
}));
