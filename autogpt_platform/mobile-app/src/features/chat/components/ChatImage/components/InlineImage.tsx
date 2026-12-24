import { Image, type ImageLoadEventData, type ImageSource } from "expo-image";
import { useState } from "react";
import { ActivityIndicator, Pressable, View } from "react-native";

import { createStyles, radius, spacing, useColors } from "@/lib/theme";

import { inlineAspectRatio } from "../helpers";
import { ImageViewer } from "./ImageViewer";

interface Props {
  /** Null while the source is still being prepared, such as the token. */
  source: ImageSource | null;
  /** A new key loads the image again. */
  sourceKey?: string;
  label: string;
  aspectRatio?: number;
  onError: () => void;
}

interface Size {
  width: number;
  height: number;
}

export function InlineImage({ source, sourceKey, label, aspectRatio, onError }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const [size, setSize] = useState<Size | null>(null);
  const [isOpen, setIsOpen] = useState(false);
  const shape = aspectRatio ?? (size ? inlineAspectRatio(size.width, size.height) : 4 / 3);

  function handleLoad(event: ImageLoadEventData) {
    setSize({ width: event.source.width, height: event.source.height });
  }

  return (
    <View style={styles.wrap}>
      <Pressable
        accessibilityRole="imagebutton"
        accessibilityLabel={label || "Image"}
        accessibilityHint="Opens full screen"
        disabled={!source}
        onPress={() => setIsOpen(true)}
        style={[
          styles.frame,
          { aspectRatio: shape },
          // A small image keeps its own width rather than being blown up.
          !aspectRatio && size ? { maxWidth: size.width } : null,
        ]}
      >
        {source ? (
          <Image
            key={sourceKey}
            source={source}
            contentFit="cover"
            transition={150}
            onLoad={handleLoad}
            onError={onError}
            style={styles.image}
          />
        ) : (
          <ActivityIndicator color={colors.textTertiary} />
        )}
      </Pressable>
      <ImageViewer
        source={isOpen ? source : null}
        label={label}
        onClose={() => setIsOpen(false)}
        onError={onError}
      />
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  wrap: { marginVertical: spacing.xs },
  frame: {
    width: "100%",
    overflow: "hidden",
    alignItems: "center",
    justifyContent: "center",
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.surface,
  },
  image: { width: "100%", height: "100%" },
}));
