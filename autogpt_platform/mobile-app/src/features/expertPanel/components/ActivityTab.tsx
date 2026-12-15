import { Text, View } from "react-native";

import { Button } from "@/components/Button";
import { createStyles, spacing, type } from "@/lib/theme";

import { useExpertActivity } from "../useExpertActivity";
import { ActivityEmptyState } from "./ActivityEmptyState";
import { ComputerSection } from "./ComputerSection";
import { RecentSection } from "./RecentSection";
import { UpcomingSection } from "./UpcomingSection";

interface Props {
  expertID: string;
  expertName: string;
  isOpen: boolean;
}

export function ActivityTab({ expertID, expertName, isOpen }: Props) {
  const { upcoming, recent, computer, hasFailed, retryFailed } = useExpertActivity(
    expertID,
    isOpen,
  );
  const styles = useStyles();
  const sections = [upcoming, recent, computer];
  const isEmpty = sections.every((section) => !section.isLoading && !section.isShown);

  if (isEmpty && !hasFailed) {
    return <ActivityEmptyState expertName={expertName} />;
  }

  return (
    <View style={styles.tab}>
      {upcoming.isLoading || upcoming.isShown ? (
        <UpcomingSection
          isLoading={upcoming.isLoading}
          schedules={upcoming.schedules}
          hiddenCount={upcoming.hiddenCount}
          onShowMore={upcoming.showMore}
          isPaused={upcoming.isPaused}
          onResume={upcoming.resume}
          isResuming={upcoming.isResuming}
          resumeError={upcoming.resumeError}
        />
      ) : null}
      {recent.isLoading || recent.isShown ? (
        <RecentSection isLoading={recent.isLoading} runs={recent.runs} />
      ) : null}
      {computer.isLoading || computer.isShown ? (
        <ComputerSection
          isLoading={computer.isLoading}
          expertID={expertID}
          expertName={expertName}
          state={computer.state}
          canWatch={computer.canWatch}
        />
      ) : null}
      {hasFailed ? (
        <View style={styles.failed}>
          <Text style={styles.failedText}>
            {isEmpty ? "Couldn't load this activity." : "Some activity didn't load."}
          </Text>
          <Button label="Try again" onPress={retryFailed} variant="secondary" size="small" />
        </View>
      ) : null}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  tab: { gap: spacing.xl },
  failed: { alignItems: "flex-start", gap: spacing.sm },
  failedText: { ...type.small, color: colors.textSecondary },
}));
