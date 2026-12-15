import { cloneElement, Fragment, isValidElement, memo } from "react";
import { Platform, View } from "react-native";
import { useMarkdown, type MarkedStyles } from "react-native-marked";

import {
  palettes,
  radius,
  spacing,
  type,
  useScheme,
  type Colors,
  type Scheme,
} from "@/lib/theme";

import { splitMarkdownBlocks } from "../markdownBlocks";
import { safeRenderers } from "./safeRenderer";

interface Props {
  text: string;
}

/** Each block parses on its own, so a streaming reply only re-parses its tail. */
export function Markdown({ text }: Props) {
  return (
    <View>
      {splitMarkdownBlocks(text).map((block, index) => (
        <MarkdownBlock key={index} text={block} />
      ))}
    </View>
  );
}

// memo-boundary: a finished block keeps its parsed nodes while the next one streams.
const MarkdownBlock = memo(function MarkdownBlock({ text }: Props) {
  const scheme = useScheme();
  safeRenderers[scheme].startParse();
  const nodes = useMarkdown(text, {
    colorScheme: scheme,
    styles: markedStyles[scheme],
    renderer: safeRenderers[scheme],
  });

  return (
    <View>
      {/*
        The shared renderer keys every node afresh on each parse, which would
        remount a streaming block's nodes on every update. Keyed by position,
        a table keeps its measured columns and its open full-screen sheet.
      */}
      {nodes.map((node, index) =>
        isValidElement(node) ? (
          cloneElement(node, { key: index })
        ) : (
          <Fragment key={index}>{node}</Fragment>
        ),
      )}
    </View>
  );
});

const MONO = Platform.select({ ios: "Menlo", default: "monospace" });

function buildMarkedStyles(colors: Colors): MarkedStyles {
  return {
    text: { ...type.body, color: colors.text },
    paragraph: { paddingVertical: spacing.xs },
    link: { color: colors.accentText },
    li: { ...type.body, color: colors.text },
    codespan: { backgroundColor: colors.surface, color: colors.text, fontFamily: MONO },
    code: {
      backgroundColor: colors.surface,
      borderRadius: radius.sm,
      padding: spacing.md,
      marginVertical: spacing.xs,
    },
    codeText: { ...type.small, color: colors.text, fontFamily: MONO },
  };
}

// Module level, like the renderers, so the hook keeps its memoised parser.
const markedStyles: Record<Scheme, MarkedStyles> = {
  dark: buildMarkedStyles(palettes.dark),
  light: buildMarkedStyles(palettes.light),
};
