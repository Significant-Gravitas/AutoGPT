import { useState, type ReactNode } from "react";
import { ScrollView, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { ExpertAvatar } from "@/components/ExpertAvatar";
import { createStyles, spacing, useColors } from "@/lib/theme";

import { PanelTabs, type PanelTab } from "./PanelTabs";
import { PanelTopBar } from "./PanelTopBar";

interface Props {
  sessionID: string;
  /** Null in a chat with Otto, who has no settings to open. */
  expertID: string | null;
  name: string;
  role: string | null;
  avatar: string | number | null;
  tint: string | null;
  notifications?: ReactNode;
  toast?: ReactNode;
  onClose: () => void;
  renderTab: (tab: PanelTab) => ReactNode;
}

/** What every chat's panel shares: the top bar, who the chat is with, and the tabs. */
export function PanelLayout({
  sessionID,
  expertID,
  name,
  role,
  avatar,
  tint,
  notifications,
  toast,
  onClose,
  renderTab,
}: Props) {
  const [tab, setTab] = useState<PanelTab>("activity");
  const insets = useSafeAreaInsets();
  const styles = useStyles();
  const colors = useColors();

  return (
    <View style={styles.panel}>
      <ScrollView
        contentContainerStyle={[
          styles.content,
          { paddingTop: insets.top + spacing.xs, paddingBottom: insets.bottom + spacing.xl },
        ]}
      >
        <PanelTopBar
          sessionID={sessionID}
          expertID={expertID}
          expertName={name}
          notifications={notifications}
          onClose={onClose}
        />
        <View style={styles.identity}>
          <ExpertAvatar
            name={name}
            source={avatar}
            size={76}
            tint={tint}
            background={colors.panelCard}
          />
          <Text accessibilityRole="header" numberOfLines={1} style={styles.name}>
            {name}
          </Text>
          {role ? (
            <Text numberOfLines={1} style={styles.role}>
              {role}
            </Text>
          ) : null}
        </View>
        <PanelTabs selected={tab} onSelect={setTab} />
        {renderTab(tab)}
      </ScrollView>
      {toast}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  panel: { flex: 1 },
  content: { gap: spacing.xl, paddingHorizontal: spacing.sm },
  identity: { alignItems: "center", gap: spacing.xs, marginTop: -spacing.sm },
  name: {
    fontSize: 20,
    lineHeight: 26,
    fontWeight: "600",
    color: colors.text,
    marginTop: spacing.sm,
  },
  role: { fontSize: 13, lineHeight: 18, color: colors.textTertiary },
}));
