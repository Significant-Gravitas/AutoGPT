import { ComputerIcon } from "@hugeicons/core-free-icons";
import { Text, View } from "react-native";

import { Button } from "@/components/Button";
import { Icon } from "@/components/Icon";
import { ComputerViewer } from "@/features/computer/components/ComputerViewer";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import { useDesktopCard } from "./useDesktopCard";

interface Props {
  /** The owner-bound stream link from the tool result. */
  link: string;
  expertID: string | null;
}

export function DesktopCard({ link, expertID }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const card = useDesktopCard(expertID);

  return (
    <View style={styles.card}>
      <View style={styles.tray}>
        <Icon icon={ComputerIcon} size={18} color={colors.textSecondary} />
      </View>
      <View style={styles.text}>
        <Text numberOfLines={1} style={styles.title}>
          {card.title}
        </Text>
        <Text style={styles.detail}>Live screen</Text>
      </View>
      <Button
        label="Watch"
        onPress={card.open}
        variant="secondary"
        size="small"
        accessibilityLabel={`Watch ${card.title}`}
      />
      <ComputerViewer link={card.isOpen ? link : null} title={card.title} onClose={card.close} />
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  card: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.surface,
  },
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
}));
