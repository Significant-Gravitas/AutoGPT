import { StyleSheet, Text, View } from "react-native";

import { createStyles, radius, spacing, type } from "@/lib/theme";

import { dollars, fieldCount, fieldRows, isHeldRead, type ApprovalItem } from "../../helpers";

interface Props {
  item: ApprovalItem;
}

/** What the call would send, spend or change, in full. */
export function RequestDetails({ item }: Props) {
  const styles = useStyles();
  const rows = fieldRows(item, { full: true });
  const tables = item.preview?.tables.filter((table) => table.name || table.fields.length) ?? [];

  return (
    <>
      {isHeldRead(item) && item.passage ? (
        <View style={styles.section}>
          <Text style={styles.caption}>What it says</Text>
          <Text selectable style={styles.passage}>
            {item.passage}
          </Text>
        </View>
      ) : null}
      {item.spend ? (
        <View style={styles.box}>
          <View style={styles.line}>
            <Text style={styles.caption}>This step</Text>
            <Text style={styles.value}>{`about ${dollars(item.spend.estimate)}`}</Text>
          </View>
          <View style={styles.line}>
            <Text style={styles.caption}>Spent in this chat</Text>
            <Text style={styles.value}>
              {`${dollars(item.spend.spent)} of ${dollars(item.spend.ceiling)}`}
            </Text>
          </View>
          <Text style={styles.caption}>
            {`Approving runs this step and adds ${dollars(item.spend.unit)} to this chat's ceiling.`}
          </Text>
        </View>
      ) : null}
      {tables.map((table, index) => (
        <View key={`${table.name}-${index}`} style={styles.box}>
          <View style={styles.line}>
            <Text style={styles.value}>{table.name || "New fields"}</Text>
            <Text style={styles.caption}>{fieldCount(table.fields.length)}</Text>
          </View>
          {table.description ? <Text style={styles.caption}>{table.description}</Text> : null}
          {table.fields.map((field, fieldIndex) => (
            <View key={`${field.name}-${fieldIndex}`} style={[styles.line, styles.divided]}>
              <View style={styles.fieldName}>
                <Text style={styles.value}>{field.name}</Text>
                {field.detail ? <Text style={styles.caption}>{field.detail}</Text> : null}
              </View>
              <Text style={styles.caption}>{field.kind}</Text>
            </View>
          ))}
        </View>
      ))}
      {rows.length > 0 ? (
        <View style={styles.box}>
          {rows.map((row, index) => (
            <View key={row.key} style={[styles.field, index > 0 && styles.divided]}>
              <Text style={styles.caption}>{row.label}</Text>
              <Text selectable style={styles.fieldValue}>
                {row.value}
              </Text>
            </View>
          ))}
        </View>
      ) : null}
    </>
  );
}

const useStyles = createStyles((colors) => ({
  section: { gap: spacing.xs },
  caption: { ...type.small, color: colors.textTertiary },
  passage: {
    ...type.small,
    fontSize: 14,
    lineHeight: 20,
    color: colors.text,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
    borderLeftWidth: 2,
    borderLeftColor: colors.borderStrong,
    backgroundColor: colors.background,
  },
  box: {
    gap: spacing.sm,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.background,
  },
  line: { flexDirection: "row", justifyContent: "space-between", alignItems: "baseline", gap: spacing.md },
  value: { ...type.label, color: colors.text, flexShrink: 1 },
  fieldName: { flex: 1, minWidth: 0 },
  field: { gap: 2 },
  fieldValue: { ...type.body, fontSize: 15, lineHeight: 21, color: colors.text },
  divided: {
    paddingTop: spacing.sm,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: colors.panelDivider,
  },
}));
