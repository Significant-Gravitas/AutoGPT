import { homeLinkTarget } from "@/features/home/helpers";
import { isSessionID } from "@/lib/api/chat";
import type { HomeAttentionItem, HomeDashboard, HomeExpert } from "@/lib/api/home";

// What the home-screen widget shows: titles, kinds and where a tap goes
// inside the app. Other code can read it, so it holds no token or address.
export const WIDGET_ITEM_LIMIT = 3;
const MAX_TITLE_LENGTH = 120;
const SCHEME = "autogpt-app";

export type WidgetItemKind = HomeAttentionItem["kind"] | "running" | "queued";

export interface WidgetItem {
  id: string;
  kind: WidgetItemKind;
  title: string;
  detail: string;
  /** `chat/<session id>`, `team`, or "" for the app's Home. */
  target: string;
}

export interface WidgetSnapshot {
  version: 1;
  updatedAt: number;
  /** One-time pass that lets Ask Otto start the microphone; see askToken.ts. */
  askToken: string | null;
  items: WidgetItem[];
}

function cut(text: string) {
  return Array.from(text.trim()).slice(0, MAX_TITLE_LENGTH).join("");
}

function withExpert(expert: HomeExpert | null | undefined, state: string) {
  return expert?.name ? `${cut(expert.name)} · ${state}` : state;
}

/** Only the app's own routes; a web page or another app's link opens Home. */
export function widgetTarget(href: string) {
  const target = homeLinkTarget(href);
  if (target?.kind === "chat") return `chat/${target.sessionID}`;
  if (target?.kind === "team") return "team";
  return "";
}

export function widgetSnapshot(
  dashboard: HomeDashboard,
  askToken: string | null,
  now = Date.now(),
): WidgetSnapshot {
  const attention = dashboard.attention.map(
    (item): WidgetItem => ({
      id: item.id,
      kind: item.kind,
      title: cut(item.title),
      detail: withExpert(item.expert, "Needs you"),
      target: widgetTarget(item.primary_action.href),
    }),
  );
  const active = dashboard.active_tasks.map(
    (task): WidgetItem => ({
      id: task.id,
      kind: task.status,
      title: cut(task.title),
      detail: withExpert(task.expert, task.status === "running" ? "Working now" : "Up next"),
      target: "",
    }),
  );
  return {
    version: 1,
    updatedAt: now,
    askToken,
    items: [...attention, ...active].slice(0, WIDGET_ITEM_LIMIT),
  };
}

/** Reads a stored snapshot back, dropping anything that isn't what the app writes. */
export function readWidgetSnapshot(json: string | null): WidgetSnapshot | null {
  if (!json) return null;
  try {
    const value = JSON.parse(json) as Partial<WidgetSnapshot>;
    if (value.version !== 1 || !Array.isArray(value.items)) return null;
    return {
      version: 1,
      updatedAt: typeof value.updatedAt === "number" ? value.updatedAt : 0,
      askToken: typeof value.askToken === "string" ? value.askToken : null,
      items: value.items.filter(isWidgetItem).slice(0, WIDGET_ITEM_LIMIT),
    };
  } catch {
    return null;
  }
}

function isWidgetItem(value: unknown): value is WidgetItem {
  if (!value || typeof value !== "object") return false;
  const item = value as Record<string, unknown>;
  return (
    typeof item.id === "string" &&
    typeof item.kind === "string" &&
    typeof item.title === "string" &&
    typeof item.detail === "string" &&
    typeof item.target === "string"
  );
}

/** The link a row opens: the chat, the team, or the app's Home. */
export function widgetLink(target: string) {
  if (target === "team") return `${SCHEME}://team`;
  const sessionID = target.startsWith("chat/") ? target.slice(5) : null;
  if (isSessionID(sessionID)) return `${SCHEME}://chat/${sessionID}`;
  return `${SCHEME}://`;
}

/** Ask Otto: an empty composer, listening only when the pass is there. */
export function askOttoLink(askToken: string | null) {
  if (!askToken) return `${SCHEME}://prompt`;
  return `${SCHEME}://prompt?dictate=1&dictationToken=${encodeURIComponent(askToken)}`;
}
