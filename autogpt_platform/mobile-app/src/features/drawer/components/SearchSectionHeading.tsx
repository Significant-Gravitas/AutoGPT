import { Text } from "react-native";

import { createStyles, spacing, type } from "@/lib/theme";

import { ROW_INSET } from "../DrawerRow";

interface Props {
  title: string;
}

export function SearchSectionHeading({ title }: Props) {
  const styles = useStyles();
  return (
    <Text accessibilityRole="header" style={styles.heading}>
      {title}
    </Text>
  );
}

const useStyles = createStyles((colors) => ({
  heading: {
    ...type.label,
    fontSize: 14,
    fontWeight: "600",
    color: colors.textSecondary,
    paddingHorizontal: ROW_INSET,
    paddingTop: spacing.lg,
    paddingBottom: spacing.xs,
  },
}));
