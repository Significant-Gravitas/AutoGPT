import { Text, View } from "react-native";

import { Switch } from "@/components/Switch";
import { createStyles, radius, spacing, type } from "@/lib/theme";

import { useExpertNotifications } from "../useExpertNotifications";

interface Props {
  expertID: string;
  expertName: string;
  isOpen: boolean;
}

/** Whether this expert's finished replies and requests notify you. */
export function NotificationsRow({ expertID, expertName, isOpen }: Props) {
  const { enabled, setEnabled, isSaving, hasFailed } = useExpertNotifications(
    expertID,
    isOpen,
  );
  const styles = useStyles();
  if (enabled === undefined) return null;
  const label = `Get notified when ${expertName} finishes or is waiting for you.`;

  return (
    <View style={styles.card}>
      <View style={styles.row}>
        <Text style={styles.label}>{label}</Text>
        <Switch
          value={enabled}
          disabled={isSaving}
          onValueChange={setEnabled}
          accessibilityLabel={label}
        />
      </View>
      {hasFailed ? (
        <Text accessibilityRole="alert" style={styles.error}>
          {"Couldn't change this. Try again."}
        </Text>
      ) : null}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  card: {
    gap: spacing.xs,
    padding: spacing.md,
    borderRadius: radius.md,
    backgroundColor: colors.panelCard,
  },
  row: { flexDirection: "row", alignItems: "center", gap: spacing.md },
  label: { ...type.small, flex: 1, color: colors.text },
  error: { ...type.small, color: colors.textSecondary },
}));
