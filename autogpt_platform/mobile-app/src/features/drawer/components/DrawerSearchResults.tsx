import type { ReactElement } from "react";
import {
  ActivityIndicator,
  SectionList,
  Text,
  View,
  type RefreshControlProps,
  type StyleProp,
  type ViewStyle,
} from "react-native";

import type { SessionSummary } from "@/lib/api/chat";
import type { Expert } from "@/lib/api/experts";
import type { WorkspaceFile } from "@/lib/api/workspace";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import { ROW_INSET } from "../DrawerRow";
import {
  noMatchText,
  type RoutineMatch,
  type SearchScope,
  type SearchSection,
} from "../helpers";
import { SearchRowView } from "./SearchRowView";
import { SearchSectionHeading } from "./SearchSectionHeading";

interface Props {
  scope: SearchScope;
  sections: SearchSection[];
  isPending: boolean;
  failures: string[];
  /** The chat list itself is loading or failed, which a chat search reads. */
  isChatListLoading: boolean;
  isChatListError: boolean;
  activeSessionID: string | undefined;
  refreshControl: ReactElement<RefreshControlProps>;
  contentContainerStyle: StyleProp<ViewStyle>;
  onOpenChat: (sessionID: string) => void;
  onChatLongPress: (session: SessionSummary) => void;
  onOpenExpert: (expert: Expert) => void;
  onOpenFile: (file: WorkspaceFile) => void;
  onOpenRoutine: (match: RoutineMatch) => void;
}

/** The drawer's search hits, a section per kind when every kind is searched. */
export function DrawerSearchResults({
  scope,
  sections,
  isPending,
  failures,
  isChatListLoading,
  isChatListError,
  activeSessionID,
  refreshControl,
  contentContainerStyle,
  ...handlers
}: Props) {
  const styles = useStyles();
  const colors = useColors();
  const readsChats = scope === "all" || scope === "chats";
  // Shown under whatever else was found, once each, so a failed source never
  // reads as "no match".
  const notices =
    readsChats && isChatListError ? ["Couldn't load your chats.", ...failures] : failures;

  function renderEmpty() {
    if (isPending || (readsChats && isChatListLoading)) {
      return <ActivityIndicator color={colors.textTertiary} />;
    }
    if (notices.length > 0) return null;
    return <Text style={styles.notice}>{noMatchText(scope)}</Text>;
  }

  function renderFooter() {
    const hasRows = sections.length > 0;
    if (!notices.length && !(isPending && hasRows)) return null;
    return (
      <View style={styles.footer}>
        {isPending && hasRows ? <ActivityIndicator color={colors.textTertiary} /> : null}
        {notices.map((failure) => (
          <Text key={failure} style={styles.notice}>
            {`${failure} Pull down to try again.`}
          </Text>
        ))}
      </View>
    );
  }

  return (
    <SectionList
      // A key per mode, so each list starts at its top.
      key="search"
      sections={sections}
      keyExtractor={(row) => row.key}
      renderItem={({ item }) => (
        <SearchRowView row={item} activeSessionID={activeSessionID} {...handlers} />
      )}
      renderSectionHeader={({ section }) =>
        scope === "all" ? <SearchSectionHeading title={section.title} /> : null
      }
      stickySectionHeadersEnabled={false}
      ListEmptyComponent={renderEmpty}
      ListFooterComponent={renderFooter}
      refreshControl={refreshControl}
      keyboardShouldPersistTaps="handled"
      keyboardDismissMode="on-drag"
      style={styles.list}
      contentContainerStyle={contentContainerStyle}
    />
  );
}

const useStyles = createStyles((colors) => ({
  list: { flex: 1 },
  footer: { gap: spacing.sm, paddingTop: spacing.sm },
  notice: {
    ...type.small,
    fontSize: 14,
    color: colors.textSecondary,
    paddingHorizontal: ROW_INSET,
    paddingTop: spacing.sm,
  },
}));
