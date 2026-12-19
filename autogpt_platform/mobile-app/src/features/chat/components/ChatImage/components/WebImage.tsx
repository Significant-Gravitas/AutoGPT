import { Image01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { Pressable, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import { InlineImage } from "./InlineImage";

interface Props {
  uri: string;
  host: string;
  label: string;
}

/**
 * An image on another site. A reply may carry text a web page planted, and
 * an image's address can carry data out, so it loads only once tapped.
 */
export function WebImage({ uri, host, label }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const [isShown, setIsShown] = useState(false);
  const [isFailed, setIsFailed] = useState(false);

  if (isFailed) {
    return <Text style={styles.failed}>{label || "Couldn't load this image."}</Text>;
  }
  if (isShown) {
    return <InlineImage source={{ uri }} label={label || host} onError={() => setIsFailed(true)} />;
  }
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={`Show image from ${host}`}
      accessibilityHint={label || undefined}
      onPress={() => setIsShown(true)}
      style={({ pressed }) => [styles.card, pressed && styles.pressed]}
    >
      <View style={styles.tray}>
        <Icon icon={Image01Icon} size={18} color={colors.textSecondary} />
      </View>
      <View style={styles.text}>
        <Text numberOfLines={2} style={styles.title}>
          {label || "Image"}
        </Text>
        <Text numberOfLines={1} style={styles.detail}>
          {host} · Tap to show
        </Text>
      </View>
    </Pressable>
  );
}

const useStyles = createStyles((colors) => ({
  card: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    padding: spacing.md,
    marginVertical: spacing.xs,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.surface,
  },
  pressed: { backgroundColor: colors.surfacePressed },
  tray: {
    width: 36,
    height: 36,
    borderRadius: radius.sm,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: colors.surfaceRaised,
  },
  text: { flex: 1, gap: 2 },
  title: { ...type.label, color: colors.text },
  detail: { ...type.small, color: colors.textTertiary },
  failed: { ...type.body, color: colors.textSecondary },
}));
