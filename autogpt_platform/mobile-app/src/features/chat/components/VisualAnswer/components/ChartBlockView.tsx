import { useState } from "react";
import { Text, View, type LayoutChangeEvent } from "react-native";

import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import { chartUnit, getChartSummary, type ChartBlock } from "../helpers";
import { chartSeriesColors } from "../tones";
import { BlockCard } from "./BlockCard";
import { ChartCanvas } from "./ChartCanvas";

interface Props {
  block: ChartBlock;
}

export function ChartBlockView({ block }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const seriesColors = chartSeriesColors(colors);
  const [width, setWidth] = useState(0);
  const { caption } = chartUnit(block.unit);

  function handleLayout(event: LayoutChangeEvent) {
    setWidth(Math.floor(event.nativeEvent.layout.width));
  }

  return (
    <BlockCard title={block.title}>
      {block.series.length > 1 ? (
        <View style={styles.legend}>
          {block.series.map((series, index) => (
            <View key={index} style={styles.legendItem}>
              <View style={[styles.swatch, { backgroundColor: seriesColors[index] }]} />
              <Text style={styles.legendLabel}>{series.name}</Text>
            </View>
          ))}
        </View>
      ) : null}
      {caption ? <Text style={styles.legendLabel}>{caption}</Text> : null}
      <View
        accessible
        accessibilityRole="image"
        accessibilityLabel={getChartSummary(block)}
        onLayout={handleLayout}
        style={styles.canvas}
      >
        {width > 0 ? <ChartCanvas block={block} width={width} height={CHART_HEIGHT} /> : null}
      </View>
    </BlockCard>
  );
}

const CHART_HEIGHT = 176;

const useStyles = createStyles((colors) => ({
  legend: { flexDirection: "row", flexWrap: "wrap", gap: spacing.md, marginBottom: spacing.sm },
  legendItem: { flexDirection: "row", alignItems: "center", gap: 6 },
  swatch: { width: 10, height: 10, borderRadius: radius.sm / 4 },
  legendLabel: { ...type.small, color: colors.textSecondary },
  canvas: { height: CHART_HEIGHT },
}));
