import { Text, View } from "react-native";

import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import type { TimelineBlock } from "../helpers";
import { STATUS_LABELS, statusDot } from "../tones";
import { BlockCard } from "./BlockCard";

interface Props {
  block: TimelineBlock;
}

/** Events or plan steps over time, joined by a line. */
export function TimelineBlockView({ block }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const lastIndex = block.items.length - 1;

  return (
    <BlockCard title={block.title}>
      {block.items.map((item, index) => {
        const status = item.status ?? "idle";
        const statusLabel = STATUS_LABELS[status];
        return (
          <View
            key={index}
            accessible
            accessibilityLabel={[item.title, item.date, statusLabel, item.detail]
              .filter(Boolean)
              .join(", ")}
            style={[styles.item, index === lastIndex && styles.lastItem]}
          >
            {index < lastIndex ? <View style={styles.line} /> : null}
            <View style={[styles.dot, { backgroundColor: statusDot(status, colors) }]} />
            <View style={styles.body}>
              <View style={styles.heading}>
                <Text style={styles.title}>{item.title}</Text>
                {item.date ? (
                  <View style={styles.datePill}>
                    <Text style={styles.date}>{item.date}</Text>
                  </View>
                ) : null}
              </View>
              {statusLabel ? (
                <Text style={[styles.status, status === "error" ? styles.error : styles.warning]}>
                  {statusLabel}
                </Text>
              ) : null}
              {item.detail ? <Text style={styles.detail}>{item.detail}</Text> : null}
            </View>
          </View>
        );
      })}
    </BlockCard>
  );
}

const DOT = 10;

const useStyles = createStyles((colors) => ({
  item: { flexDirection: "row", gap: spacing.md, paddingBottom: spacing.lg },
  lastItem: { paddingBottom: 0 },
  line: {
    position: "absolute",
    left: DOT / 2 - 0.5,
    top: DOT + 8,
    bottom: 0,
    width: 1,
    backgroundColor: colors.borderBase,
  },
  dot: { width: DOT, height: DOT, borderRadius: DOT / 2, marginTop: 6 },
  body: { flex: 1, gap: 2 },
  heading: { flexDirection: "row", alignItems: "flex-start", gap: spacing.sm },
  title: { ...type.label, flex: 1, color: colors.text },
  datePill: {
    paddingHorizontal: spacing.sm,
    paddingVertical: 1,
    borderRadius: radius.pill,
    backgroundColor: colors.surfaceRaised,
  },
  date: { ...type.small, fontWeight: "500", color: colors.textSecondary, fontVariant: ["tabular-nums"] },
  status: { ...type.small, fontWeight: "500" },
  warning: { color: colors.warning },
  error: { color: colors.error },
  detail: { ...type.small, color: colors.textSecondary },
}));
