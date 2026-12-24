import { ExpertAvatar } from "@/components/ExpertAvatar";
import type { SessionSummary } from "@/lib/api/chat";
import type { Expert } from "@/lib/api/experts";
import type { WorkspaceFile } from "@/lib/api/workspace";
import { cadenceText } from "@/features/expertPanel/routineHelpers";
import { FileThumbnail } from "@/features/files/components/FileThumbnail";
import { fileDetailLine } from "@/features/files/listHelpers";
import { avatarSource, avatarTint, roleLine } from "@/features/team/helpers";

import type { RoutineMatch, SearchRow } from "../helpers";
import { SearchItemRow } from "./SearchItemRow";
import { SearchResultRow } from "./SearchResultRow";

interface Props {
  row: SearchRow;
  activeSessionID: string | undefined;
  onOpenChat: (sessionID: string) => void;
  onChatLongPress: (session: SessionSummary) => void;
  onOpenExpert: (expert: Expert) => void;
  onOpenFile: (file: WorkspaceFile) => void;
  onOpenRoutine: (match: RoutineMatch) => void;
}

/** One search hit, drawn the way its kind is drawn elsewhere in the app. */
export function SearchRowView({
  row,
  activeSessionID,
  onOpenChat,
  onChatLongPress,
  onOpenExpert,
  onOpenFile,
  onOpenRoutine,
}: Props) {
  switch (row.kind) {
    case "chat":
      return (
        <SearchResultRow
          match={row.match}
          isActive={row.match.session.id === activeSessionID}
          onOpenChat={onOpenChat}
          onLongPress={onChatLongPress}
        />
      );
    case "expert":
      return (
        <SearchItemRow
          title={row.expert.name}
          meta={roleLine(row.expert)}
          leading={<ExpertLeading expert={row.expert} />}
          onPress={() => onOpenExpert(row.expert)}
        />
      );
    case "file":
      return (
        <SearchItemRow
          title={row.file.name}
          meta={fileDetailLine(row.file)}
          leading={<FileThumbnail file={row.file} />}
          onPress={() => onOpenFile(row.file)}
        />
      );
    case "routine": {
      const { routine, expert } = row.match;
      return (
        <SearchItemRow
          title={routine.title}
          meta={`${expert.name} · ${routine.enabled ? cadenceText(routine) : "Off"}`}
          leading={<ExpertLeading expert={expert} />}
          onPress={() => onOpenRoutine(row.match)}
        />
      );
    }
  }
}

function ExpertLeading({ expert }: { expert: Expert }) {
  return (
    <ExpertAvatar
      name={expert.name}
      source={avatarSource(expert)}
      tint={avatarTint(expert)}
      size={28}
    />
  );
}
