import { Text, View } from "react-native";

import { Button } from "@/components/Button";
import { BottomSheet } from "@/features/connections/components/BottomSheet";
import { createStyles, spacing, type } from "@/lib/theme";

import { markAskedForPush } from "./pushState";
import { registerForPush } from "./registerForPush";

interface Props {
  isVisible: boolean;
  onDone: () => void;
}

/** Says what push is for before the system asks. Closing it counts as "Not now". */
export function PushPrimer({ isVisible, onDone }: Props) {
  const styles = useStyles();

  function turnOn() {
    markAskedForPush();
    onDone();
    void registerForPush({ prompt: true });
  }

  function notNow() {
    markAskedForPush();
    onDone();
  }

  return (
    <BottomSheet isOpen={isVisible} onClose={notNow}>
      <View style={styles.body}>
        <Text accessibilityRole="header" style={styles.heading}>
          Know when your team needs you
        </Text>
        <Text style={styles.text}>
          Get a notification when a reply is ready or something is waiting on your approval.
        </Text>
        <View style={styles.buttons}>
          <Button label="Turn on notifications" onPress={turnOn} fullWidth />
          <Button label="Not now" variant="secondary" onPress={notNow} fullWidth />
        </View>
      </View>
    </BottomSheet>
  );
}

const useStyles = createStyles((colors) => ({
  body: { gap: spacing.md },
  heading: { ...type.headline, color: colors.text },
  text: { ...type.body, color: colors.textSecondary },
  buttons: { gap: spacing.md, marginTop: spacing.sm },
}));
