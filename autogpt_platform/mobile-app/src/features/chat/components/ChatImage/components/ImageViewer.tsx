import { Cancel01Icon } from "@hugeicons/core-free-icons";
import type { ImageSource } from "expo-image";
import { Modal, Pressable, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { Icon } from "@/components/Icon";
import { ImageView } from "@/features/files/components/viewers/ImageView";
import { createStyles, radius, spacing, type } from "@/lib/theme";

// The photo viewer is black in both themes, so its controls are white.
const ON_BLACK = "#FFFFFF";

interface Props {
  /** Null keeps the viewer closed. */
  source: ImageSource | null;
  label: string;
  onClose: () => void;
  onError: () => void;
}

/** An image full screen, as the Photos app shows it. */
export function ImageViewer({ source, label, onClose, onError }: Props) {
  const styles = useStyles();
  const insets = useSafeAreaInsets();

  function handleError() {
    onClose();
    onError();
  }

  return (
    <Modal
      visible={source !== null}
      animationType="fade"
      statusBarTranslucent
      onRequestClose={onClose}
    >
      <View style={styles.screen}>
        <View style={[styles.header, { paddingTop: insets.top + spacing.sm }]}>
          <Text numberOfLines={1} style={styles.title}>
            {label}
          </Text>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel="Close"
            hitSlop={8}
            onPress={onClose}
            style={({ pressed }) => [styles.close, pressed && styles.pressed]}
          >
            <Icon icon={Cancel01Icon} size={20} color={ON_BLACK} />
          </Pressable>
        </View>
        {source ? <ImageView source={source} label={label || "Image"} onError={handleError} /> : null}
      </View>
    </Modal>
  );
}

const useStyles = createStyles(() => ({
  screen: { flex: 1, backgroundColor: "#000000" },
  header: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.lg,
    paddingBottom: spacing.sm,
  },
  title: { ...type.label, flex: 1, color: ON_BLACK },
  close: {
    width: 40,
    height: 40,
    borderRadius: radius.pill,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: "rgba(255,255,255,0.12)",
  },
  pressed: { opacity: 0.7 },
}));
