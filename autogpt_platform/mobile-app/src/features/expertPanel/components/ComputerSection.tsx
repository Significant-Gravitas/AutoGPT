import { ComputerIcon } from "@hugeicons/core-free-icons";
import { Text, View } from "react-native";

import { Button } from "@/components/Button";
import { Icon } from "@/components/Icon";
import { ComputerViewer } from "@/features/computer/components/ComputerViewer";
import { computerTitle } from "@/features/computer/helpers";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import { useWatchComputer } from "../useWatchComputer";
import { ActivityRow } from "./ActivityRow";
import { ActivitySection } from "./ActivitySection";

interface Props {
  isLoading: boolean;
  expertID: string;
  expertName: string;
  state: string | null;
  canWatch: boolean;
}

export function ComputerSection({ isLoading, expertID, expertName, state, canWatch }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const screen = useWatchComputer(expertID);
  const title = computerTitle(expertName);

  return (
    <ActivitySection title="Computer" isLoading={isLoading}>
      <View>
        <ActivityRow
          title={title}
          detail={state}
          trailing={
            canWatch ? (
              <Button
                label="Watch"
                onPress={screen.watch}
                isLoading={screen.isOpening}
                variant="secondary"
                size="small"
                accessibilityLabel={`Watch ${title}`}
              />
            ) : (
              <View style={styles.tray}>
                <Icon icon={ComputerIcon} size={20} color={colors.textTertiary} />
              </View>
            )
          }
        />
        {screen.error ? <Text style={styles.error}>{screen.error}</Text> : null}
        <ComputerViewer link={screen.link} title={title} onClose={screen.close} />
      </View>
    </ActivitySection>
  );
}

const useStyles = createStyles((colors) => ({
  tray: {
    width: 40,
    height: 32,
    borderRadius: radius.sm,
    alignItems: "center",
    justifyContent: "center",
    backgroundColor: colors.panelTabTrack,
  },
  error: {
    ...type.small,
    color: colors.error,
    paddingHorizontal: spacing.md,
    paddingBottom: spacing.md,
  },
}));
