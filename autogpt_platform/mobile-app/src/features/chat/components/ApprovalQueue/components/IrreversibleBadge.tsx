import { Text } from "react-native";

import { createStyles, radius, spacing, type } from "@/lib/theme";

export function IrreversibleBadge() {
  const styles = useStyles();
  return <Text style={styles.badge}>{"Can't be undone"}</Text>;
}

const useStyles = createStyles((colors) => ({
  badge: {
    ...type.small,
    fontWeight: "500",
    alignSelf: "flex-start",
    overflow: "hidden",
    paddingHorizontal: spacing.xs + 2,
    paddingVertical: 1,
    borderRadius: radius.sm,
    color: colors.error,
    backgroundColor: colors.errorSurface,
  },
}));
