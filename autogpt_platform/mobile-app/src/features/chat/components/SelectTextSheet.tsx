import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { Modal, Platform, StyleSheet, Text, TextInput, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { Button } from "@/components/Button";
import { IconButton } from "@/components/IconButton";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import { selectedPart } from "../quote";

interface Props {
  text: string;
  onClose: () => void;
  onAddToChat: (selection: string) => void;
}

/**
 * A message's words in a field that can't be typed in, so any part of them
 * can be selected and quoted in the composer. Mounted only while open.
 */
export function SelectTextSheet({ text, onClose, onAddToChat }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const insets = useSafeAreaInsets();
  const [selection, setSelection] = useState({ start: 0, end: 0 });
  // A page sheet starts below the status bar on iOS; full screen elsewhere.
  const topInset = Platform.OS === "ios" ? 0 : insets.top;
  const hasSelection = selection.start !== selection.end;

  function handleSelectionChange(event: {
    nativeEvent: { selection: { start: number; end: number } };
  }) {
    setSelection(event.nativeEvent.selection);
  }

  function handleAdd() {
    onAddToChat(selectedPart(text, selection));
  }

  return (
    <Modal
      visible
      animationType="slide"
      presentationStyle="pageSheet"
      onRequestClose={onClose}
    >
      <View style={[styles.screen, { paddingTop: topInset }]}>
        <View style={styles.header}>
          <Text accessibilityRole="header" style={styles.title}>
            Select text
          </Text>
          <IconButton icon={Cancel01Icon} label="Close" onPress={onClose} />
        </View>
        <TextInput
          accessibilityLabel="Message text"
          value={text}
          multiline
          // iOS can select in a field that can't be edited; Android can't
          // (it turns the field off), so there it stays editable with no keyboard.
          editable={Platform.OS !== "ios"}
          showSoftInputOnFocus={false}
          onSelectionChange={handleSelectionChange}
          selectionColor={colors.brand}
          scrollEnabled
          style={styles.field}
        />
        <View style={[styles.footer, { paddingBottom: insets.bottom + spacing.md }]}>
          <Text style={styles.hint}>
            {hasSelection
              ? "Adds the selected part as a quote."
              : "Select a part to quote, or add the whole message."}
          </Text>
          <Button label="Add to chat" onPress={handleAdd} fullWidth />
        </View>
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
  field: {
    ...type.body,
    flex: 1,
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.lg,
    color: colors.text,
    textAlignVertical: "top",
  },
  footer: {
    gap: spacing.sm,
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.md,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: colors.border,
  },
  hint: { ...type.small, color: colors.textSecondary, textAlign: "center" },
}));
