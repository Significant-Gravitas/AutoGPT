import { Cancel01Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";
import {
  Modal,
  Platform,
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
  type ViewStyle,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { IconButton } from "@/components/IconButton";
import { createStyles, spacing, type } from "@/lib/theme";

import { sheetColumns } from "../helpers";
import { TableGrid } from "./TableGrid";

interface Props {
  isOpen: boolean;
  onClose: () => void;
  natural: number[];
  header: ReactNode[][];
  rows: ReactNode[][][];
  tableStyle?: ViewStyle;
  rowStyle?: ViewStyle;
  cellStyle?: ViewStyle;
}

/**
 * The table on a screen of its own, where it scrolls both ways with nothing
 * else (the thread, the drawers, a message's long press) taking the swipe.
 */
export function TableSheet({ isOpen, onClose, natural, ...grid }: Props) {
  const styles = useStyles();
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  // A page sheet starts below the status bar on iOS; full screen elsewhere.
  const topInset = Platform.OS === "ios" ? 0 : insets.top;
  const widths = sheetColumns(natural, width - spacing.lg * 2);

  return (
    <Modal
      visible={isOpen}
      animationType="slide"
      presentationStyle="pageSheet"
      onRequestClose={onClose}
    >
      <View style={[styles.screen, { paddingTop: topInset }]}>
        <View style={styles.header}>
          <Text accessibilityRole="header" style={styles.title}>
            Table
          </Text>
          <IconButton icon={Cancel01Icon} label="Close" onPress={onClose} />
        </View>
        <ScrollView
          contentContainerStyle={[styles.content, { paddingBottom: insets.bottom + spacing.xl }]}
        >
          <ScrollView horizontal contentContainerStyle={styles.row}>
            <TableGrid {...grid} widths={widths} />
          </ScrollView>
        </ScrollView>
      </View>
    </Modal>
  );
}

const useStyles = createStyles((colors) => ({
  screen: { flex: 1, backgroundColor: colors.background },
  header: {
    flexDirection: "row",
    alignItems: "center",
    paddingLeft: spacing.lg,
    paddingRight: spacing.sm,
    paddingVertical: spacing.sm,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: colors.border,
  },
  title: { ...type.label, flex: 1, color: colors.text },
  content: { paddingTop: spacing.lg },
  row: { paddingHorizontal: spacing.lg },
}));
