import { Pressable, Text, View } from "react-native";

import { createStyles, spacing, type } from "@/lib/theme";

import { usePushGroup } from "../usePushGroup";
import { SettingsGroup } from "./SettingsGroup";
import { SwitchRow } from "./SwitchRow";

/** Push on this phone: the user's own switch, previews, or the way to the phone's settings. */
export function PushGroup() {
  const push = usePushGroup();
  const styles = useStyles();

  // Unknown yet, or a simulator: no group that would then vanish.
  if (push.status === null || push.status === "unavailable") return null;

  function handlePushChange(isOn: boolean) {
    void push.setPushOn(isOn);
  }

  function handlePreviewsChange(isOn: boolean) {
    void push.setPreviews(isOn);
  }

  function renderRows() {
    if (push.status === "denied") {
      return [
        <View key="denied" style={styles.row}>
          <Text accessibilityLiveRegion="polite" style={styles.text}>
            {"Notifications are off for AutoGPT in your phone's settings."}
          </Text>
        </View>,
        <Pressable
          key="open"
          accessibilityRole="button"
          onPress={push.openSettings}
          style={({ pressed }) => [styles.row, pressed && styles.pressed]}
        >
          <Text style={styles.actionText}>Open settings</Text>
        </Pressable>,
      ];
    }
    const isOn = push.status === "on";
    return [
      <SwitchRow
        key="push"
        label="Push notifications"
        value={isOn}
        disabled={push.isChanging}
        onValueChange={handlePushChange}
      />,
      push.error ? (
        <View key="error" style={styles.row}>
          <Text accessibilityLiveRegion="polite" style={styles.error}>
            {push.error}
          </Text>
        </View>
      ) : null,
      <SwitchRow
        key="previews"
        label="Show previews"
        description="Show what a message says on the lock screen."
        value={push.isShowingPreviews}
        disabled={push.isChanging || !isOn}
        onValueChange={handlePreviewsChange}
      />,
    ];
  }

  return (
    <SettingsGroup title="Push" note="On this phone. Replies, and anything waiting on you.">
      {renderRows()}
    </SettingsGroup>
  );
}

const useStyles = createStyles((colors) => ({
  row: {
    justifyContent: "center",
    minHeight: 52,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
  },
  pressed: { backgroundColor: colors.surfacePressed },
  text: { ...type.body, color: colors.text },
  actionText: { ...type.body, color: colors.accentText },
  error: { ...type.small, color: colors.error },
}));
