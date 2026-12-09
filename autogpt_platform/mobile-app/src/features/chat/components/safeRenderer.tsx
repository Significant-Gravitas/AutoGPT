import type { ReactNode } from "react";
import {
  Linking,
  StyleSheet,
  Text,
  View,
  type ImageStyle,
  type TextStyle,
  type ViewStyle,
} from "react-native";
import { Renderer } from "react-native-marked";

import { palettes, type, type Colors, type Scheme } from "@/lib/theme";

import { MarkdownTable } from "./MarkdownTable/MarkdownTable";

const WEB_URL_RE = /^https?:\/\//i;

type SafeStyles = ReturnType<typeof buildSafeStyles>;

/**
 * Replies may carry text planted by a web page, so images are never fetched
 * (their URL could carry data out) and only web links open on a tap.
 */
class SafeRenderer extends Renderer {
  private readonly safeStyles: SafeStyles;

  constructor(safeStyles: SafeStyles) {
    super();
    this.safeStyles = safeStyles;
  }

  override link(
    children: string | ReactNode[],
    href: string,
    styles?: TextStyle,
    title?: string,
  ): ReactNode {
    return this.safeLink(children, href, styles, title);
  }

  override image(
    _uri: string,
    alt?: string,
    _style?: ImageStyle,
    title?: string,
  ): ReactNode {
    const label = alt || title;
    if (!label) return null;
    return (
      <Text key={this.getKey()} style={this.safeStyles.alt}>
        {label}
      </Text>
    );
  }

  override linkImage(
    href: string,
    _imageUrl: string,
    alt?: string,
    _style?: ImageStyle,
    title?: string,
  ): ReactNode {
    return this.safeLink(alt || title || href, href, this.safeStyles.link, title);
  }

  // Lines wrap instead of scrolling sideways: in the chat that swipe competes
  // with the thread, the drawers and the message's long press.
  override code(
    text: string,
    _language?: string,
    containerStyle?: ViewStyle,
    textStyle?: TextStyle,
  ): ReactNode {
    return (
      <View key={this.getKey()} style={containerStyle}>
        <Text selectable style={textStyle}>
          {text}
        </Text>
      </View>
    );
  }

  override table(
    header: ReactNode[][],
    rows: ReactNode[][][],
    tableStyle?: ViewStyle,
    rowStyle?: ViewStyle,
    cellStyle?: ViewStyle,
  ): ReactNode {
    return (
      <MarkdownTable
        key={this.getKey()}
        header={header}
        rows={rows}
        tableStyle={tableStyle}
        rowStyle={rowStyle}
        cellStyle={cellStyle}
      />
    );
  }

  private safeLink(
    children: string | ReactNode[],
    href: string,
    styles: TextStyle | undefined,
    title: string | undefined,
  ) {
    if (!WEB_URL_RE.test(href)) {
      return (
        <Text key={this.getKey()} style={[styles, this.safeStyles.plain]}>
          {children}
        </Text>
      );
    }
    return (
      <Text
        key={this.getKey()}
        accessibilityRole="link"
        accessibilityLabel={title || undefined}
        onPress={() => openWebLink(href)}
        style={[styles, this.safeStyles.link]}
      >
        {children}
      </Text>
    );
  }
}

function openWebLink(href: string) {
  Linking.openURL(href).catch(() => undefined);
}

function buildSafeStyles(colors: Colors) {
  return StyleSheet.create({
    alt: { ...type.body, color: colors.textSecondary },
    link: { color: colors.accentText },
    plain: { color: colors.text },
  });
}

// One per scheme, so the markdown hook keeps a stable renderer.
export const safeRenderers: Record<Scheme, SafeRenderer> = {
  dark: new SafeRenderer(buildSafeStyles(palettes.dark)),
  light: new SafeRenderer(buildSafeStyles(palettes.light)),
};
