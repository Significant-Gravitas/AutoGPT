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

import { ChatImage } from "./ChatImage/ChatImage";
import { chatImageSource } from "./ChatImage/helpers";
import { MarkdownTable } from "./MarkdownTable/MarkdownTable";

const WEB_URL_RE = /^https?:\/\//i;

type SafeStyles = ReturnType<typeof buildSafeStyles>;

/**
 * Replies may carry text planted by a web page, so an image from another site
 * waits for a tap before it loads (its URL could carry data out), and only web
 * links open on a tap. Workspace images load from the backend straight away.
 */
class SafeRenderer extends Renderer {
  private readonly safeStyles: SafeStyles;
  private readonly imagesSeen = new Map<string, number>();

  constructor(safeStyles: SafeStyles) {
    super();
    this.safeStyles = safeStyles;
  }

  /**
   * Call before each parse. The library keys every node at random, so a
   * streaming paragraph would remount its image (closing its viewer, undoing
   * a tap to show) each time text after it arrives; an image is keyed by its
   * address and how many times that address came before it in the block.
   */
  startParse() {
    this.imagesSeen.clear();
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
    uri: string,
    alt?: string,
    _style?: ImageStyle,
    title?: string,
  ): ReactNode {
    const label = alt || title;
    const source = chatImageSource(uri);
    if (source) {
      const seen = this.imagesSeen.get(uri) ?? 0;
      this.imagesSeen.set(uri, seen + 1);
      return <ChatImage key={`image:${seen}:${uri}`} source={source} label={label ?? ""} />;
    }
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
