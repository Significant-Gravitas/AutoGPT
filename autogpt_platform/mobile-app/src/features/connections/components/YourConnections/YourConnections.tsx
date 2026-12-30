import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { View } from "react-native";

import { Button } from "@/components/Button";
import { ActivitySection } from "@/features/expertPanel/components/ActivitySection";
import { RetryNotice } from "@/features/files/components/RetryNotice";
import { OTTO_NAME } from "@/lib/otto";
import { createStyles, spacing } from "@/lib/theme";

import { AddConnectionSheet } from "../AddConnectionSheet/AddConnectionSheet";
import { ConnectionRow } from "../ConnectionRow";
import { ConnectionsEmptyState } from "../ConnectionsEmptyState";
import { useYourConnections } from "./useYourConnections";

interface Props {
  sessionID: string;
  isOpen: boolean;
}

/**
 * The Connections tab in a chat with Otto, who can use every account you have
 * connected. You disconnect one in Settings on the web, so the rows have no button.
 */
export function YourConnections({ sessionID, isOpen }: Props) {
  const tab = useYourConnections(isOpen);
  const styles = useStyles();
  const title = `${OTTO_NAME} can use`;

  function renderBody() {
    if (tab.hasFailed) {
      return <RetryNotice message="Couldn't load your connections." onRetry={tab.retry} />;
    }
    if (tab.isLoading) {
      return <ActivitySection title={title} isLoading>{null}</ActivitySection>;
    }
    if (tab.accounts.length === 0) {
      return <ConnectionsEmptyState name={OTTO_NAME} onAdd={tab.openAdd} />;
    }
    return (
      <>
        <ActivitySection title={title} isLoading={false}>
          {tab.accounts.map((account) => (
            <ConnectionRow
              key={account.id}
              name={account.name}
              detail={account.detail}
              logoID={account.logoID}
            />
          ))}
        </ActivitySection>
        <Button
          label="Add connection"
          onPress={tab.openAdd}
          leadingIcon={PlusSignIcon}
          fullWidth
        />
      </>
    );
  }

  return (
    <View style={styles.tab}>
      {renderBody()}
      <AddConnectionSheet
        isOpen={tab.isAdding}
        onClose={tab.closeAdd}
        sessionID={sessionID}
        expertID={null}
      />
    </View>
  );
}

const useStyles = createStyles(() => ({
  tab: { gap: spacing.xl },
}));
