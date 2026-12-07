import { ArrowExpand01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";
import { Pressable, Text, useWindowDimensions, View, type ViewStyle } from "react-native";
import { ScrollView } from "react-native-gesture-handler";

import { Icon } from "@/components/Icon";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import { TableGrid } from "./components/TableGrid";
import { TableSheet } from "./components/TableSheet";
import { cellKey } from "./helpers";
import { useMarkdownTable } from "./useMarkdownTable";

interface Props {
  header: ReactNode[][];
  rows: ReactNode[][][];
  tableStyle?: ViewStyle;
  rowStyle?: ViewStyle;
  cellStyle?: ViewStyle;
}

/**
 * Columns take the width their text needs and the table wraps to fit the
 * screen, so most tables need no sideways swipe. One that still doesn't fit
 * scrolls (on gesture handler's scroll view, so the swipe beats the message's
 * long press and the drawers) and opens full screen, where a swipe always works.
 */
export function MarkdownTable({ header, rows, tableStyle, rowStyle, cellStyle }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const { width: windowWidth } = useWindowDimensions();
  const table = useMarkdownTable({ columns: header.length, rows: rows.length + 1 });
  const grid = { header, rows, tableStyle, rowStyle, cellStyle };

  return (
    <View onLayout={table.handleContainerLayout}>
      {/*
        Every cell laid out unwrapped, out of sight, to size the columns. As
        wide as the screen, not the chat, so the full-screen sheet can give a
        column more room than the chat has.
      */}
      <View
        pointerEvents="none"
        accessibilityElementsHidden
        importantForAccessibility="no-hide-descendants"
        style={[styles.measure, { width: windowWidth }]}
      >
        {[header, ...rows].map((cells, row) =>
          cells.map((cell, column) => {
            const key = cellKey(row, column);
            return (
              <View
                key={key}
                style={cellStyle}
                onLayout={(event) => table.handleCellLayout(key, event)}
              >
                {cell}
              </View>
            );
          }),
        )}
      </View>
      <ScrollView
        horizontal
        nestedScrollEnabled
        showsHorizontalScrollIndicator={false}
        style={!table.isSized && styles.unsized}
      >
        <TableGrid {...grid} widths={table.widths} />
      </ScrollView>
      {table.isWide ? (
        <Pressable
          accessibilityRole="button"
          hitSlop={8}
          onPress={table.openSheet}
          style={({ pressed }) => [styles.expand, pressed && styles.pressed]}
        >
          <Icon icon={ArrowExpand01Icon} size={14} color={colors.textSecondary} />
          <Text style={styles.expandLabel}>Full screen</Text>
        </Pressable>
      ) : null}
      {/* Outside the condition, so an open sheet stays open if the table stops being wide. */}
      <TableSheet
        {...grid}
        isOpen={table.isSheetOpen}
        onClose={table.closeSheet}
        natural={table.natural}
      />
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  measure: {
    position: "absolute",
    top: 0,
    left: 0,
    height: 0,
    overflow: "hidden",
    opacity: 0,
    alignItems: "flex-start",
  },
  // Out of sight for the one frame before the columns are sized.
  unsized: { opacity: 0 },
  expand: {
    alignSelf: "flex-end",
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.xs,
    marginTop: spacing.xs,
    paddingHorizontal: spacing.sm,
    paddingVertical: spacing.xs,
    borderRadius: radius.pill,
  },
  pressed: { backgroundColor: colors.surfacePressed },
  expandLabel: { ...type.small, color: colors.textSecondary },
}));
