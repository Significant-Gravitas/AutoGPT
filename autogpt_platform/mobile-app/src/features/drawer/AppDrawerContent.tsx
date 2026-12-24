import {
  BubbleChatIcon,
  Folder01Icon,
  Store01Icon,
  UserGroupIcon,
} from "@hugeicons/core-free-icons";
import type { DrawerContentComponentProps } from "expo-router/drawer";
import { ActivityIndicator, FlatList, RefreshControl, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { Toast } from "@/components/Toast";
import { RenameChatSheet } from "@/features/chats/components/RenameChatSheet";
import { useChatActions } from "@/features/chats/useChatActions";
import { FileViewer } from "@/features/files/components/FileViewer";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import { DrawerHeader } from "./components/DrawerHeader";
import { DrawerSearchResults } from "./components/DrawerSearchResults";
import { ExpertRecentRow } from "./components/ExpertRecentRow";
import { NewChatButton } from "./components/NewChatButton";
import { RecentHeading } from "./components/RecentHeading";
import { SearchScopeChips } from "./components/SearchScopeChips";
import { UserMenu } from "./components/UserMenu";
import { DrawerRow, ROW_INSET } from "./DrawerRow";
import { chatTitle } from "./helpers";
import { useAppDrawer } from "./useAppDrawer";

// The floating buttons' height, plus room to scroll the last row clear of them.
const FOOTER_CLEARANCE = 48 + spacing.xl;

interface Props {
  navigation: DrawerContentComponentProps["navigation"];
}

export function AppDrawerContent({ navigation }: Props) {
  const insets = useSafeAreaInsets();
  const {
    query,
    setQuery,
    scope,
    setScope,
    isSearchOpen,
    openSearch,
    closeSearch,
    isSearching,
    groups,
    sections,
    isSearchPending,
    searchFailures,
    openFile,
    setOpenFile,
    isLoading,
    isError,
    refetch,
    isRefetching,
    email,
    userName,
    userImage,
    activeSessionID,
    openChat,
    openExpert,
    openRoutine,
    newChat,
    openTeam,
    openMarketplace,
    openFiles,
    openAllChats,
    openSettings,
    handleSignOut,
  } = useAppDrawer(navigation);
  const { openMenu, renameTarget, closeRename, submitRename, toast } =
    useChatActions();
  const styles = useStyles();
  const colors = useColors();
  const footerBottom = insets.bottom + spacing.sm;
  const listPadding = { paddingBottom: footerBottom + FOOTER_CLEARANCE };

  function handleRefresh() {
    void refetch();
  }

  function closeFile() {
    setOpenFile(null);
  }

  function renderEmpty() {
    if (isLoading) return <ActivityIndicator color={colors.textTertiary} />;
    return (
      <Text style={styles.notice}>
        {isError
          ? "Couldn't load your chats. Pull down to try again."
          : "Your chats will show up here."}
      </Text>
    );
  }

  function renderListHeader() {
    if (isSearchOpen) return <RecentHeading />;
    return (
      <>
        <View style={styles.nav}>
          <DrawerRow icon={UserGroupIcon} label="Your team" onPress={openTeam} />
          <DrawerRow icon={Store01Icon} label="Marketplace" onPress={openMarketplace} />
          <DrawerRow icon={BubbleChatIcon} label="All chats" onPress={openAllChats} />
          <DrawerRow icon={Folder01Icon} label="Files" onPress={openFiles} />
        </View>
        <RecentHeading />
      </>
    );
  }

  function renderRefresh() {
    return (
      <RefreshControl
        refreshing={isRefetching}
        onRefresh={handleRefresh}
        tintColor={colors.textTertiary}
      />
    );
  }

  return (
    <View style={[styles.container, { paddingTop: insets.top + spacing.sm }]}>
      <DrawerHeader
        isSearchOpen={isSearchOpen}
        query={query}
        onChangeQuery={setQuery}
        onOpenSearch={openSearch}
        onCloseSearch={closeSearch}
      />
      {isSearchOpen ? <SearchScopeChips scope={scope} onChange={setScope} /> : null}
      {isSearching ? (
        <DrawerSearchResults
          scope={scope}
          sections={sections}
          isPending={isSearchPending}
          failures={searchFailures}
          isChatListLoading={isLoading}
          isChatListError={isError}
          activeSessionID={activeSessionID}
          refreshControl={renderRefresh()}
          contentContainerStyle={[styles.searchContent, listPadding]}
          onOpenChat={openChat}
          onChatLongPress={openMenu}
          onOpenExpert={openExpert}
          onOpenFile={setOpenFile}
          onOpenRoutine={openRoutine}
        />
      ) : (
        <FlatList
          key="recent"
          data={groups}
          keyExtractor={(group) => group.key}
          renderItem={({ item }) => (
            <ExpertRecentRow
              group={item}
              isActive={item.sessions.some((session) => session.id === activeSessionID)}
              onOpenChat={openChat}
              onLongPress={openMenu}
            />
          )}
          ListHeaderComponent={renderListHeader()}
          ListEmptyComponent={renderEmpty}
          refreshControl={renderRefresh()}
          keyboardShouldPersistTaps="handled"
          keyboardDismissMode="on-drag"
          style={styles.list}
          contentContainerStyle={[styles.listContent, listPadding]}
        />
      )}
      {/* Floats over the list, which scrolls underneath. */}
      <View style={[styles.footer, { bottom: footerBottom }]}>
        <NewChatButton onPress={newChat} />
        <UserMenu
          name={userName ?? null}
          email={email ?? null}
          image={userImage ?? null}
          onOpenSettings={openSettings}
          onSignOut={handleSignOut}
        />
      </View>
      <RenameChatSheet
        isOpen={renameTarget !== null}
        initialTitle={renameTarget ? chatTitle(renameTarget) : ""}
        onClose={closeRename}
        onSubmit={submitRename}
      />
      <FileViewer file={openFile} onClose={closeFile} />
      {toast ? <Toast toast={toast} /> : null}
    </View>
  );
}

// No background: the drawer is see-through, so the page's shadow falls on the
// menu's grey behind it (the app layout's root).
const useStyles = createStyles((colors) => ({
  container: { flex: 1 },
  nav: { paddingTop: spacing.sm },
  list: { flex: 1 },
  listContent: { flexGrow: 1, gap: 2, paddingHorizontal: spacing.md },
  searchContent: {
    flexGrow: 1,
    gap: 2,
    paddingHorizontal: spacing.md,
    paddingTop: spacing.sm,
  },
  notice: {
    ...type.small,
    fontSize: 14,
    color: colors.textSecondary,
    paddingHorizontal: ROW_INSET,
    paddingTop: spacing.sm,
  },
  footer: {
    position: "absolute",
    left: 0,
    right: 0,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: spacing.xl,
    pointerEvents: "box-none",
  },
}));
