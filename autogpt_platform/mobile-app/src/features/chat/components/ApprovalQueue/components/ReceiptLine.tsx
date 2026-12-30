import { Cancel01Icon, InformationCircleIcon, Tick02Icon } from "@hugeicons/core-free-icons";
import { Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import { headlineText, type Receipt } from "../helpers";

interface Props {
  receipt: Receipt;
}

export function ReceiptLine({ receipt }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const [icon, color] =
    receipt.outcome === "approved"
      ? [Tick02Icon, colors.success]
      : receipt.outcome === "rejected"
        ? [Cancel01Icon, colors.textTertiary]
        : [InformationCircleIcon, colors.textTertiary];

  return (
    <View
      accessible
      accessibilityLabel={`${headlineText(receipt.item)}: ${receipt.text}`}
      style={styles.row}
    >
      <Icon icon={icon} size={14} color={color} />
      <Text style={styles.headline} numberOfLines={1}>
        {headlineText(receipt.item)}
      </Text>
      <Text style={styles.outcome}>{`· ${receipt.text}`}</Text>
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
  },
  headline: { ...type.small, flexShrink: 1, color: colors.textSecondary },
  outcome: { ...type.small, color: colors.textTertiary },
}));
