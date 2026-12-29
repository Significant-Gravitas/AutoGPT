import { requireOptionalNativeModule } from "expo";
import { Platform } from "react-native";

import { showPreviews } from "@/features/push/pushState";
import { getSession } from "@/lib/api/chat";
import type { Expert } from "@/lib/api/experts";
import { registerLiveActivity, removeLiveActivity } from "@/lib/api/liveActivities";
import { listChatReviews } from "@/lib/api/reviews";

import { activityIdentity, chatLink, registrationKey } from "./helpers";

// The iPhone's lock screen and Dynamic Island follow a task started from the
// phone. `modules/task-activity` starts the activity and hands over its push
// token; the backend pushes each step to that token and ends it.

interface TokenEvent {
  activityId: string;
  sessionId: string;
  token: string;
  /** Unix seconds, on the phone's clock. */
  startedAt: number;
}

interface EndEvent {
  activityId: string;
  sessionId: string;
}

interface Subscription {
  remove(): void;
}

interface NativeTaskActivity {
  isEnabled(): boolean;
  /** Whether the chat has an activity on the lock screen now. */
  isRunning(sessionId: string): boolean;
  /** Moves on at each sign-out; read when a start is asked for. */
  generation(): number;
  /** Refuses every start asked for before now. */
  invalidate(): void;
  start(options: {
    sessionId: string;
    name: string;
    tint: string;
    avatarUrl: string | null;
    link: string;
    generation: number;
  }): Promise<string | null>;
  resume(): Promise<void>;
  end(sessionId: string): Promise<void>;
  endAll(): Promise<void>;
  addListener(event: "onPushToken", listener: (event: TokenEvent) => void): Subscription;
  addListener(event: "onEnd", listener: (event: EndEvent) => void): Subscription;
}

const native =
  Platform.OS === "ios"
    ? requireOptionalNativeModule<NativeTaskActivity>("AutoGPTTaskActivity")
    : null;

// What the server last took for each activity, so a token seen again isn't
// sent again; only the newest counts, so going back to an earlier previews
// choice is sent too.
const registered = new Map<string, string>();
// Each activity's registrations still under way, so they reach the server in
// the order they were made and an older one never lands last.
const sending = new Map<string, Promise<void>>();
// Activities that ended: a registration still queued for one is dropped.
const ended = new Set<string>();
// How many tasks each chat has started, so a check that began for one task
// never ends the next one's activity.
const starts = new Map<string, number>();
// Starts still under way, so an end can't overtake the start it should end.
const starting = new Map<string, Promise<void>>();

interface StartArgs {
  sessionID: string;
  expertID: string | null;
  /** The team list as the app last loaded it. */
  experts: Expert[] | undefined;
}

/** Shows the task on the lock screen. Never throws: the message is sent either way. */
export function startTaskActivity(args: StartArgs) {
  if (!native) return Promise.resolve();
  starts.set(args.sessionID, (starts.get(args.sessionID) ?? 0) + 1);
  // Read now, so a sign-out after this call refuses the start.
  const generation = native.generation();
  const start = requestActivity(native, args, generation).finally(() => {
    if (starting.get(args.sessionID) === start) starting.delete(args.sessionID);
  });
  starting.set(args.sessionID, start);
  return start;
}

async function requestActivity(
  native: NativeTaskActivity,
  { sessionID, expertID, experts }: StartArgs,
  generation: number,
) {
  try {
    if (!native.isEnabled()) return;
    const identity = activityIdentity(expertID, experts);
    await native.start({
      sessionId: sessionID,
      name: identity.name,
      tint: identity.tint,
      avatarUrl: identity.avatarUrl,
      link: chatLink(sessionID),
      generation,
    });
  } catch {
    // Live Activities turned off for the app, or too many at once.
  }
}

/** Passes tokens to the server as they come, and forgets ended activities. */
export function watchTaskActivities() {
  if (!native) return () => undefined;
  const tokens = native.addListener("onPushToken", (event) => {
    void sendToken(event);
  });
  const ends = native.addListener("onEnd", (event) => {
    void forget(event.activityId);
  });
  resumeTaskActivities();
  return () => {
    tokens.remove();
    ends.remove();
  };
}

/**
 * Sends every running activity's token again, e.g. after the previews choice
 * changed or on coming back to the app. The server then also ends one whose
 * task finished while its last push could not get through.
 */
export function resumeTaskActivities() {
  registered.clear();
  native?.resume().catch(() => undefined);
}

/** The task's send was refused, or its finish was seen in the app. */
export async function endTaskActivity(sessionID: string) {
  if (!native) return;
  const task = starts.get(sessionID);
  await starting.get(sessionID);
  // A new task started in the chat while this waited: that one stays.
  if (starts.get(sessionID) !== task) return;
  await native.end(sessionID).catch(() => undefined);
}

/**
 * The task finished while its chat was on screen, so the person saw it. A task
 * that waits on an approval or a question keeps showing "Needs you", and so
 * does one whose state can't be read: the server's last push decides then.
 */
export async function endSeenTaskActivity(sessionID: string) {
  if (!native?.isRunning(sessionID)) return;
  const task = starts.get(sessionID);
  try {
    if (await waitsOnPerson(sessionID)) return;
  } catch {
    return;
  }
  // A new task started in the chat while the server was asked.
  if (starts.get(sessionID) !== task) return;
  await endTaskActivity(sessionID);
}

/** At sign-out: nothing of this account stays on the lock screen. The server
 * drops its tokens with the session. */
export function endTaskActivities() {
  native?.invalidate();
  registered.clear();
  ended.clear();
  native?.endAll().catch(() => undefined);
}

async function waitsOnPerson(sessionID: string) {
  const [reviews, detail] = await Promise.all([
    listChatReviews(sessionID),
    // Only the question is read, not the messages.
    getSession(sessionID, { limit: 1 }),
  ]);
  return (
    reviews.some((review) => review.status === "WAITING") ||
    detail.metadata?.pending_question != null
  );
}

function sendToken(event: TokenEvent) {
  const sent = (sending.get(event.activityId) ?? Promise.resolve()).then(() =>
    register(event),
  );
  sending.set(event.activityId, sent);
  void sent.finally(() => {
    if (sending.get(event.activityId) === sent) sending.delete(event.activityId);
  });
  return sent;
}

async function register({ activityId, sessionId, token, startedAt }: TokenEvent) {
  // Read as it goes out, so the newest previews choice is the one sent.
  if (ended.has(activityId)) return;
  const previews = showPreviews();
  const key = registrationKey(activityId, token, previews);
  if (registered.get(activityId) === key) return;
  try {
    await registerLiveActivity({
      activity_id: activityId,
      session_id: sessionId,
      push_token: token,
      show_previews: previews,
      // An age, so the phone's clock never has to match the server's.
      started_seconds_ago: Math.max(0, Date.now() / 1000 - startedAt),
    });
    registered.set(activityId, key);
  } catch {
    // The next resume sends it again.
  }
}

async function forget(activityID: string) {
  ended.add(activityID);
  registered.delete(activityID);
  // After any registration still under way, so none can land after the removal.
  await sending.get(activityID);
  try {
    await removeLiveActivity(activityID);
  } catch {
    // The server drops it when the task ends, or with the session.
  }
}
