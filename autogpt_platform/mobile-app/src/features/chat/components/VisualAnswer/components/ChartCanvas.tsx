import Svg, { Circle, G, Line, Path, Rect, Text as SvgText } from "react-native-svg";

import { useColors } from "@/lib/theme";

import {
  chartTicks,
  chartUnit,
  chartX,
  chartY,
  formatTick,
  visibleLabelIndexes,
  type ChartBlock,
} from "../helpers";
import { chartSeriesColors } from "../tones";

interface Props {
  block: ChartBlock;
  width: number;
  height: number;
}

const TOP = 18;
const BOTTOM = 20;
const RIGHT = 4;
const FONT = 11;
const MAX_BAR = 24;

/** A line, area or bar chart drawn from the block's numbers alone. */
export function ChartCanvas({ block, width, height }: Props) {
  const colors = useColors();
  const seriesColors = chartSeriesColors(colors);
  const isBar = block.kind === "bar";
  const count = block.x_labels.length;
  const ticks = chartTicks(block.series.flatMap((series) => series.values));
  const { tickSuffix } = chartUnit(block.unit);
  const step = ticks[1] - ticks[0];
  const tickLabels = ticks.map((tick) => `${formatTick(tick, step)}${tickSuffix}`);
  const left = Math.max(...tickLabels.map((label) => label.length)) * 6.5 + 8;
  const plotWidth = Math.max(1, width - left - RIGHT);
  const plotHeight = height - TOP - BOTTOM;
  const baseline = chartY(0, ticks, TOP, plotHeight);

  function x(index: number) {
    return chartX({ index, count, left, width: plotWidth, isBar });
  }

  function y(value: number) {
    return chartY(value, ticks, TOP, plotHeight);
  }

  const slot = plotWidth / count;
  const barWidth = Math.min(MAX_BAR, (slot * 0.7) / block.series.length);
  const annotationIndex = block.annotation ? block.x_labels.indexOf(block.annotation.x) : -1;

  return (
    <Svg width={width} height={height}>
      {ticks.map((tick, index) => (
        <Line
          key={`grid-${index}`}
          x1={left}
          x2={left + plotWidth}
          y1={y(tick)}
          y2={y(tick)}
          stroke={colors.border}
          strokeDasharray="3 4"
        />
      ))}
      {tickLabels.map((label, index) => (
        <SvgText
          key={`tick-${index}`}
          x={left - 6}
          y={y(ticks[index]) + FONT / 3}
          fontSize={FONT}
          fill={colors.textTertiary}
          textAnchor="end"
        >
          {label}
        </SvgText>
      ))}
      {visibleLabelIndexes(count, plotWidth).map((index) => (
        <SvgText
          key={`x-${index}`}
          x={x(index)}
          y={height - 4}
          fontSize={FONT}
          fill={colors.textTertiary}
          textAnchor={labelAnchor(x(index), left, left + plotWidth)}
        >
          {block.x_labels[index]}
        </SvgText>
      ))}
      {annotationIndex >= 0 && block.annotation ? (
        <>
          <Line
            x1={x(annotationIndex)}
            x2={x(annotationIndex)}
            y1={TOP}
            y2={TOP + plotHeight}
            stroke={colors.textSecondary}
            strokeDasharray="3 3"
          />
          <SvgText
            x={x(annotationIndex)}
            y={TOP - 6}
            fontSize={FONT}
            fill={colors.textSecondary}
            textAnchor={labelAnchor(x(annotationIndex), left, left + plotWidth)}
          >
            {block.annotation.label}
          </SvgText>
        </>
      ) : null}
      {block.series.map((series, seriesIndex) => {
        const color = seriesColors[seriesIndex];
        if (isBar) {
          const offset = (seriesIndex - block.series.length / 2) * barWidth;
          return series.values.map((value, index) => (
            <Rect
              key={`bar-${seriesIndex}-${index}`}
              x={x(index) + offset + 1}
              y={Math.min(y(value), baseline)}
              width={Math.max(1, barWidth - 2)}
              height={Math.max(1, Math.abs(y(value) - baseline))}
              rx={3}
              fill={color}
            />
          ));
        }
        if (count === 1) {
          return (
            <Circle key={`dot-${seriesIndex}`} cx={x(0)} cy={y(series.values[0])} r={4} fill={color} />
          );
        }
        const line = series.values
          .map((value, index) => `${index === 0 ? "M" : "L"}${x(index)} ${y(value)}`)
          .join(" ");
        return (
          <G key={`series-${seriesIndex}`}>
            {block.kind === "area" ? (
              <Path
                d={`${line} L${x(count - 1)} ${baseline} L${x(0)} ${baseline} Z`}
                fill={color}
                fillOpacity={0.15}
              />
            ) : null}
            <Path d={line} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round" />
          </G>
        );
      })}
    </Svg>
  );
}

/** Labels at the plot's edges grow inward, so none is cut off. */
function labelAnchor(x: number, left: number, right: number) {
  if (x - left < 24) return "start";
  if (right - x < 24) return "end";
  return "middle";
}
