import type { ReactNode } from "react";
import { StyleSheet, View, type ViewStyle } from "react-native";

import { createStyles } from "@/lib/theme";

interface Props {
  header: ReactNode[][];
  rows: ReactNode[][][];
  widths: number[];
  tableStyle?: ViewStyle;
  rowStyle?: ViewStyle;
  cellStyle?: ViewStyle;
}

export function TableGrid({ header, rows, widths, tableStyle, rowStyle, cellStyle }: Props) {
  const styles = useStyles();
  const { borderColor, borderWidth = StyleSheet.hairlineWidth } = tableStyle ?? {};
  // Each cell draws its top and right edge, the table its left and bottom.
  const tableBorder = { borderColor, borderLeftWidth: borderWidth, borderBottomWidth: borderWidth };
  const cellBorder = { borderColor, borderTopWidth: borderWidth, borderRightWidth: borderWidth };

  function renderRow(cells: ReactNode[], key: string, isHeader: boolean) {
    return (
      <View key={key} style={[styles.row, rowStyle, isHeader && styles.header]}>
        {cells.map((cell, index) => (
          <View key={index} style={[{ width: widths[index] }, cellBorder, cellStyle]}>
            {cell}
          </View>
        ))}
      </View>
    );
  }

  return (
    <View style={tableBorder}>
      {renderRow(header, "header", true)}
      {rows.map((row, index) => renderRow(row, `row-${index}`, false))}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  row: { flexDirection: "row" },
  header: { backgroundColor: colors.surface },
}));
