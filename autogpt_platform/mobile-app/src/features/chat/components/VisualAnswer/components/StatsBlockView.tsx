import { Text, View } from "react-native";

import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import type { StatsBlock } from "../helpers";
import { toneSurface, toneText } from "../tones";

interface Props {
  block: StatsBlock;
}

/** Headline numbers, two to a row. */
export function StatsBlockView({ block }: Props) {
  const styles = useStyles();
  const colors = useColors();
  return (
    <View style={styles.grid}>
      {block.items.map((item, index) => {
        const tone = item.tone ?? "neutral";
        return (
          <View
            key={index}
            accessible
            accessibilityLabel={[item.label, item.value, item.change].filter(Boolean).join(", ")}
            style={[styles.tile, { backgroundColor: toneSurface(tone, colors) }]}
          >
            <Text style={styles.label}>{item.label}</Text>
            <Text style={styles.value}>{item.value}</Text>
            {item.change ? (
              <Text style={[styles.change, { color: toneText(tone, colors) }]}>{item.change}</Text>
            ) : null}
          </View>
        );
      })}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  grid: { flexDirection: "row", flexWrap: "wrap", gap: spacing.sm },
  tile: {
    flexGrow: 1,
    flexBasis: "45%",
    gap: 2,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
  },
  label: { ...type.small, fontWeight: "500", color: colors.textSecondary },
  value: { ...type.headline, color: colors.text, fontVariant: ["tabular-nums"] },
  change: { ...type.small, fontWeight: "500", fontVariant: ["tabular-nums"] },
}));
