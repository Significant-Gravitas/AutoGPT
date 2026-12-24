import type { ReactNode } from "react";
import { Text, View } from "react-native";

import { createStyles, radius, spacing, type } from "@/lib/theme";

interface Props {
  title?: string | null;
  children: ReactNode;
}

export function BlockCard({ title, children }: Props) {
  const styles = useStyles();
  return (
    <View style={styles.card}>
      {title ? (
        <Text accessibilityRole="header" style={styles.title}>
          {title.toUpperCase()}
        </Text>
      ) : null}
      {children}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  card: {
    padding: spacing.lg,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.surface,
  },
  title: {
    ...type.small,
    fontWeight: "500",
    letterSpacing: 0.6,
    color: colors.textSecondary,
    marginBottom: spacing.md,
  },
}));
