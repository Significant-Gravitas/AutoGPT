import {
  FlexWidget,
  SvgWidget,
  TextWidget,
  type HexColor,
} from "react-native-android-widget";

import { palettes, type Colors } from "@/lib/theme";

import {
  askOttoLink,
  widgetLink,
  type WidgetItem,
  type WidgetSnapshot,
} from "../snapshot";

// Android draws these from JSX in the background; see widgetTaskHandler.tsx.
export const ANDROID_WIDGETS = ["AskOtto", "NeedsYou"] as const;
export type AndroidWidgetName = (typeof ANDROID_WIDGETS)[number];

const RADIUS = 22;

interface Props {
  snapshot: WidgetSnapshot | null;
  colors: Colors;
}

function hex(color: string) {
  return color as HexColor;
}

function micSVG(color: string) {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0"/><path d="M12 18v4"/></svg>`;
}

/** Both looks, so the launcher follows the phone's light or dark setting. */
export function androidWidget(name: AndroidWidgetName, snapshot: WidgetSnapshot | null) {
  const Widget = name === "AskOtto" ? AskOttoWidget : NeedsYouWidget;
  return {
    light: <Widget snapshot={snapshot} colors={palettes.light} />,
    dark: <Widget snapshot={snapshot} colors={palettes.dark} />,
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

function NeedsYouWidget({ snapshot, colors }: Props) {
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
      <Body snapshot={snapshot} colors={colors} />
    </FlexWidget>
  );
}

function Body({ snapshot, colors }: Props) {
  const items = snapshot?.items ?? [];
  if (items.length === 0) {
    const note = snapshot ? "Nothing needs you right now." : "Open AutoGPT to see what needs you.";
    return <TextWidget text={note} style={{ fontSize: 14, color: hex(colors.textTertiary) }} />;
  }
  return (
    <FlexWidget style={{ width: "match_parent", flexDirection: "column", flexGap: 4 }}>
      {items.map((item) => (
        <Row key={item.id} item={item} colors={colors} />
      ))}
      <TextWidget
        text={`Updated ${updatedLabel(snapshot?.updatedAt ?? 0)}`}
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
