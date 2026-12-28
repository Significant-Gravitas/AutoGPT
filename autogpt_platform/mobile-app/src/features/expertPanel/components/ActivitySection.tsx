import { Children, Fragment, type ReactNode } from "react";
import { StyleSheet, Text, View } from "react-native";

import { createStyles, spacing } from "@/lib/theme";

interface Props {
  title: string;
  isLoading: boolean;
  /** The size of the titles in Otto's panel. */
  isLargeTitle?: boolean;
  /** A button at the end of the title's line. */
  action?: ReactNode;
  children: ReactNode;
}

export function ActivitySection({ title, isLoading, isLargeTitle, action, children }: Props) {
  const styles = useStyles();
  const rows = Children.toArray(children);

  return (
    <View style={[styles.section, isLargeTitle && styles.largeSection]}>
      <View style={[styles.header, isLargeTitle && styles.largeHeader]}>
        <Text accessibilityRole="header" style={isLargeTitle ? styles.largeTitle : styles.title}>
          {title}
        </Text>
        {action}
      </View>
      <View style={styles.card}>
        {isLoading ? (
          <View
            accessibilityLabel={`Loading ${title.toLowerCase()}`}
            style={styles.placeholder}
          >
            <View style={styles.placeholderLine} />
          </View>
        ) : (
          rows.map((row, index) => (
            <Fragment key={index}>
              {index > 0 ? <View style={styles.hairline} /> : null}
              {row}
            </Fragment>
          ))
        )}
      </View>
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  section: { gap: spacing.sm },
  largeSection: { gap: 10 },
  header: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: spacing.md,
  },
  largeHeader: { paddingHorizontal: spacing.xs },
  largeTitle: {
    fontSize: 20,
    lineHeight: 25,
    fontWeight: "700",
    letterSpacing: -0.2,
    color: colors.text,
  },
  title: { fontSize: 13, lineHeight: 18, color: colors.textTertiary },
  card: {
    backgroundColor: colors.panelCard,
    borderRadius: 16,
    overflow: "hidden",
  },
  hairline: {
    height: StyleSheet.hairlineWidth,
    backgroundColor: colors.border,
    marginLeft: spacing.md,
  },
  placeholder: { paddingHorizontal: spacing.md, paddingVertical: spacing.lg },
  placeholderLine: {
    height: 14,
    width: "60%",
    borderRadius: 7,
    backgroundColor: colors.surfacePressed,
  },
}));
