import type { ReactNode } from "react";
import { Pressable, Text, View } from "react-native";

import { createStyles, radius, spacing, type } from "@/lib/theme";

import { ROW_INSET } from "../DrawerRow";

interface Props {
  title: string;
  meta: string | null;
  leading: ReactNode;
  onPress: () => void;
}

/** An expert, file or routine the drawer's search found; chats have their own row. */
export function SearchItemRow({ title, meta, leading, onPress }: Props) {
  const styles = useStyles();
  return (
    <Pressable
      accessibilityRole="button"
      onPress={onPress}
      style={({ pressed }) => [styles.row, pressed && styles.pressed]}
    >
      {leading}
      <View style={styles.body}>
        <Text numberOfLines={1} style={styles.title}>
          {title}
        </Text>
        {meta ? (
          <Text numberOfLines={1} style={styles.meta}>
            {meta}
          </Text>
        ) : null}
      </View>
    </Pressable>
  );
}

const useStyles = createStyles((colors) => ({
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    minHeight: 56,
    paddingHorizontal: ROW_INSET - 3,
    paddingVertical: spacing.xs,
    borderRadius: radius.md,
  },
  pressed: { backgroundColor: colors.surfacePressed },
  body: { flex: 1, minWidth: 0 },
  title: { ...type.body, fontSize: 17, lineHeight: 22, color: colors.text },
  meta: { ...type.small, fontSize: 14, color: colors.textSecondary },
}));
