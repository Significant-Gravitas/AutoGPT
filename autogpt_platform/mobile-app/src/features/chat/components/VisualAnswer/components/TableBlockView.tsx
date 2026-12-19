import { StyleSheet, Text } from "react-native";

import { createStyles, spacing, type } from "@/lib/theme";

import { MarkdownTable } from "../../MarkdownTable/MarkdownTable";
import { getNumericColumns, type TableBlock } from "../helpers";
import { BlockCard } from "./BlockCard";

interface Props {
  block: TableBlock;
}

/** Rows of exact values, laid out like a table in a reply. */
export function TableBlockView({ block }: Props) {
  const styles = useStyles();
  const numeric = getNumericColumns(block);

  function cell(text: string, column: number, isHeader: boolean) {
    return [
      <Text
        key={column}
        style={[
          isHeader ? styles.heading : styles.cell,
          column === 0 && !isHeader && styles.first,
          numeric[column] && styles.number,
        ]}
      >
        {text}
      </Text>,
    ];
  }

  return (
    <BlockCard title={block.title}>
      <MarkdownTable
        header={block.columns.map((column, index) => cell(column, index, true))}
        rows={block.rows.map((row) => block.columns.map((_column, index) => cell(row[index] ?? "", index, false)))}
        tableStyle={styles.table}
        cellStyle={styles.cellBox}
      />
    </BlockCard>
  );
}

const useStyles = createStyles((colors) => ({
  table: { borderColor: colors.borderBase, borderWidth: StyleSheet.hairlineWidth },
  cellBox: { paddingHorizontal: spacing.sm + 2, paddingVertical: spacing.sm },
  heading: { ...type.small, fontWeight: "500", color: colors.textSecondary },
  cell: { ...type.small, color: colors.text },
  first: { fontWeight: "500" },
  number: { textAlign: "right", fontVariant: ["tabular-nums"] },
}));
