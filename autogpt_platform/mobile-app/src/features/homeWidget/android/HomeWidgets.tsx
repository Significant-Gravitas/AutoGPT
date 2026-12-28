import { PixelRatio } from "react-native";
import {
  FlexWidget,
  SvgWidget,
  TextWidget,
  type HexColor,
} from "react-native-android-widget";

import { palettes, type Colors } from "@/lib/theme";

import {
  askOttoLink,
  WIDGET_ITEM_LIMIT,
  widgetLink,
  type WidgetItem,
  type WidgetSnapshot,
} from "../snapshot";

// Android draws these from JSX in the background; see widgetTaskHandler.tsx.
export const ANDROID_WIDGETS = ["AskOtto", "NeedsYou"] as const;
export type AndroidWidgetName = (typeof ANDROID_WIDGETS)[number];

const RADIUS = 22;
// What needs you, in dp at the default text size: the padding, header, gaps
// and "Updated" line, and one row with its gap. A short widget shows only the
// rows that fit, fewer when the phone's text is larger, and none when even
// one would push the "Updated" line out.
const LIST_CHROME_HEIGHT = 83;
const ROW_HEIGHT = 30;

interface Props {
  snapshot: WidgetSnapshot | null;
  colors: Colors;
  rows: number;
}

/** How many rows fit a widget this tall; all of them when the height is unknown. */
export function rowsThatFit(height?: number) {
  if (!height) return WIDGET_ITEM_LIMIT;
  const scale = Math.max(1, PixelRatio.getFontScale());
  const rows = Math.floor((height - LIST_CHROME_HEIGHT * scale) / (ROW_HEIGHT * scale));
  return Math.min(WIDGET_ITEM_LIMIT, Math.max(0, rows));
}

function hex(color: string) {
  return color as HexColor;
}

function micSVG(color: string) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0"/><path d="M12 18v4"/></svg>`;
}

/** Both looks, so the launcher follows the phone's light or dark setting. */
export function androidWidget(
  name: AndroidWidgetName,
  snapshot: WidgetSnapshot | null,
  height?: number,
) {
  const Widget = name === "AskOtto" ? AskOttoWidget : NeedsYouWidget;
  const rows = rowsThatFit(height);
  return {
    light: <Widget snapshot={snapshot} colors={palettes.light} rows={rows} />,
    dark: <Widget snapshot={snapshot} colors={palettes.dark} rows={rows} />,
  };
}

function AskOttoWidget({ snapshot, colors }: Props) {
  return (
    <FlexWidget
      clickAction="OPEN_URI"
      clickActionData={{ uri: askOttoLink(snapshot?.askToken ?? null) }}
      accessibilityLabel="Ask Otto"
      style={{
        height: "match_parent",
        width: "match_parent",
        padding: 16,
        borderRadius: RADIUS,
        backgroundColor: hex(colors.surface),
        flexDirection: "column",
        justifyContent: "space-between",
      }}
    >
      <FlexWidget
        style={{
          width: 44,
          height: 44,
          borderRadius: 22,
          backgroundColor: hex(colors.brand),
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        <SvgWidget svg={micSVG(colors.onBrand)} style={{ width: 22, height: 22 }} />
      </FlexWidget>
      <TextWidget
        text="Ask Otto"
        style={{ fontSize: 18, fontWeight: "600", color: hex(colors.text) }}
      />
    </FlexWidget>
  );
}

function NeedsYouWidget({ snapshot, colors, rows }: Props) {
  return (
    <FlexWidget
      clickAction="OPEN_APP"
      style={{
        height: "match_parent",
        width: "match_parent",
        padding: 14,
        borderRadius: RADIUS,
        backgroundColor: hex(colors.surface),
        flexDirection: "column",
        flexGap: 6,
      }}
    >
      <FlexWidget
        style={{ width: "match_parent", flexDirection: "row", alignItems: "center" }}
      >
        <TextWidget
          text="What needs you"
          style={{ fontSize: 14, fontWeight: "600", color: hex(colors.textSecondary) }}
        />
        <FlexWidget style={{ flex: 1 }} />
        <FlexWidget
          clickAction="OPEN_URI"
          clickActionData={{ uri: askOttoLink(snapshot?.askToken ?? null) }}
          accessibilityLabel="Ask Otto"
          style={{
            paddingHorizontal: 12,
            paddingVertical: 6,
            borderRadius: 16,
            backgroundColor: hex(colors.brand),
            flexDirection: "row",
            alignItems: "center",
            flexGap: 6,
          }}
        >
          <SvgWidget svg={micSVG(colors.onBrand)} style={{ width: 14, height: 14 }} />
          <TextWidget
            text="Ask Otto"
            style={{ fontSize: 13, fontWeight: "600", color: hex(colors.onBrand) }}
          />
        </FlexWidget>
      </FlexWidget>
      <Body snapshot={snapshot} colors={colors} rows={rows} />
    </FlexWidget>
  );
}

function Note({ text, colors }: { text: string; colors: Colors }) {
  return <TextWidget text={text} style={{ fontSize: 14, color: hex(colors.textTertiary) }} />;
}

function Body({ snapshot, colors, rows }: Props) {
  if (!snapshot) return <Note text="Open AutoGPT to see what needs you." colors={colors} />;
  return (
    <FlexWidget style={{ width: "match_parent", flexDirection: "column", flexGap: 4 }}>
      {snapshot.items.length === 0 ? (
        <Note text="Nothing needs you right now." colors={colors} />
      ) : (
        snapshot.items
          .slice(0, rows)
          .map((item) => <Row key={item.id} item={item} colors={colors} />)
      )}
      <TextWidget
        text={`Updated ${updatedLabel(snapshot.updatedAt)}`}
        style={{ fontSize: 11, color: hex(colors.textTertiary) }}
      />
    </FlexWidget>
  );
}

function updatedLabel(updatedAt: number) {
  return new Date(updatedAt).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
}

function dotColor(item: WidgetItem, colors: Colors) {
  if (item.kind === "running") return colors.success;
  if (item.kind === "queued") return colors.textTertiary;
  return colors.warning;
}

function Row({ item, colors }: { item: WidgetItem; colors: Colors }) {
  return (
    <FlexWidget
      clickAction="OPEN_URI"
      clickActionData={{ uri: widgetLink(item.target) }}
      accessibilityLabel={`${item.title}, ${item.detail}`}
      style={{
        width: "match_parent",
        paddingVertical: 3,
        flexDirection: "row",
        alignItems: "center",
        flexGap: 10,
      }}
    >
      <FlexWidget
        style={{ width: 8, height: 8, borderRadius: 4, backgroundColor: hex(dotColor(item, colors)) }}
      />
      <FlexWidget style={{ flex: 1 }}>
        <TextWidget
          text={item.title}
          maxLines={1}
          truncate="END"
          style={{ fontSize: 14, fontWeight: "500", color: hex(colors.text) }}
        />
      </FlexWidget>
      <TextWidget
        text={item.detail}
        maxLines={1}
        truncate="END"
        style={{ fontSize: 12, color: hex(colors.textTertiary) }}
      />
    </FlexWidget>
  );
}
