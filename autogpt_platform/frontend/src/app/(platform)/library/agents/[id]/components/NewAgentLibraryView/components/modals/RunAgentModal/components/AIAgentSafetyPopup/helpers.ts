import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { Key, storage } from "@/services/storage/local-storage";

// A human-in-the-loop step only waits for review while its safe mode is on.
// Missing settings fall back to the backend's GraphSettings default: on.
function hasReviewOn(agent: LibraryAgent) {
  return (
    agent.has_human_in_the_loop &&
    (agent.settings?.human_in_the_loop_safe_mode ?? true)
  );
}

export function shouldShowSafetyPopup(agent: LibraryAgent) {
  return hasReviewOn(agent) && !getSeenAgentIDs().includes(agent.id);
}

export function markSafetyPopupSeen(agentID: string) {
  const seenAgentIDs = getSeenAgentIDs();
  if (seenAgentIDs.includes(agentID)) return;
  storage.set(
    Key.AI_AGENT_SAFETY_POPUP_SHOWN,
    JSON.stringify([...seenAgentIDs, agentID]),
  );
}

// A stored value that isn't a list of IDs counts as none seen, so the run
// still starts.
function getSeenAgentIDs(): string[] {
  const seenAgentsJSON = storage.get(Key.AI_AGENT_SAFETY_POPUP_SHOWN);
  if (!seenAgentsJSON) return [];
  try {
    const seen: unknown = JSON.parse(seenAgentsJSON);
    return Array.isArray(seen)
      ? seen.filter((id): id is string => typeof id === "string")
      : [];
  } catch {
    return [];
  }
}
