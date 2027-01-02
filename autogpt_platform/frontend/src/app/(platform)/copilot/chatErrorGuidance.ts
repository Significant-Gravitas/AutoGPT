import {
  paywallDetail,
  TEAM_ORG_PLAN_REQUIRED,
} from "@/components/contextual/PaywallToast/paywall-detail";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { organizationRefusalMessage } from "@/services/org-team/lost-organization";
import { CopilotAuthError } from "./helpers";
import { gaveMessageBack } from "./returnedMessages";
import {
  ChatUnavailableError,
  DroppedSendError,
  isUnexpectedRefusal,
  MessageTooLongError,
  UnconfirmedSendError,
} from "./stream/turnRuntime";

export type ChatErrorAction = "sign-in" | "new-chat" | "plans" | "resend";

const CONNECTION_DROPPED =
  "The connection dropped before your message was sent. Check your connection and send it again.";

export interface ChatErrorGuidance {
  /** What happened, and what will work next. */
  title: string;
  action: ChatErrorAction | null;
  /** A small muted line under the guidance. */
  note?: string;
}

interface Scope {
  /** The person works in a team organization, whose plan decides there. */
  isTeamOrg?: boolean;
}

/** Guidance for a failed send or stream; it promises a resend only where one can succeed. */
export function describeChatError(
  error: Error,
  { isTeamOrg = false }: Scope = {},
): ChatErrorGuidance {
  const status = statusOf(error);
  if (
    error instanceof CopilotAuthError ||
    status === 401 ||
    /authentication failed|not authenticated/i.test(error.message)
  )
    return {
      title: "You're signed out. Sign in again to keep chatting.",
      action: "sign-in",
    };
  if (error instanceof ChatUnavailableError || status === 404)
    return {
      title: "This chat no longer exists. Start a new chat to keep going.",
      action: "new-chat",
    };
  if (error instanceof MessageTooLongError)
    return {
      title: "Your message is too long. Shorten it and send again.",
      action: null,
    };
  if (/prompt is too long/i.test(error.message))
    return {
      title:
        "This conversation is too long to continue. Start a new chat to keep going.",
      action: "new-chat",
    };
  // Work in an organization the sender lost (whose place the personal one
  // has taken already) or an archived one: say why, in their words.
  const organizationRefusal = organizationRefusalOf(error, status);
  if (organizationRefusal)
    return {
      title: "This message wasn't sent.",
      action: null,
      note: organizationRefusal,
    };
  // In a team organization a personal plan can't help: say what the
  // backend said, which names the organization's own way forward.
  if (status === 402 && isTeamOrg)
    return {
      title: "This message wasn't sent.",
      action: null,
      note: paywallDetail(error) ?? TEAM_ORG_PLAN_REQUIRED,
    };
  if (status === 402)
    return {
      title: "Sending needs an active plan, so this message wasn't sent.",
      action: "plans",
    };
  // Another reply holds the chat; the server says when to send it again.
  // One nobody typed, such as an expert's first hello, isn't "this message".
  if (status === 409 && gaveMessageBack(error))
    return {
      title: "This message wasn't sent.",
      action: null,
      note: paywallDetail(error),
    };
  if (status === 429 || /usage limit/i.test(error.message))
    return {
      title: "You've reached a usage limit, so this message wasn't sent.",
      action: null,
    };
  // The app only sends what the server accepts, so this is our bug.
  if (status !== null && isUnexpectedRefusal(status))
    return {
      title:
        "The request was refused. Reload the page and try again; if it keeps happening, contact support.",
      action: null,
      note: "The system maintainer has been notified of the issue",
    };
  if (status !== null && status >= 500)
    return {
      title:
        "The server had a problem. Please try sending your message again in a moment.",
      action: null,
    };
  if (error instanceof DroppedSendError)
    return { title: CONNECTION_DROPPED, action: "resend" };
  if (error instanceof UnconfirmedSendError)
    return {
      title:
        "We couldn't confirm your message was sent. Check your connection and send it again.",
      action: "resend",
    };
  // Only the stream runtime checks a dropped send and can send it again.
  if (error.name === "TypeError")
    return { title: CONNECTION_DROPPED, action: null };
  return {
    title: "Something went wrong. Please try sending your message again.",
    action: null,
  };
}

function statusOf(error: Error) {
  const status = (error as { status?: unknown }).status;
  return typeof status === "number" ? status : null;
}

// The refusal's body: an API error's, or the JSON a refused send carries as
// its message.
function organizationRefusalOf(error: Error, status: number | null) {
  if (status === null) return undefined;
  const body =
    error instanceof ApiError ? error.response : parseJson(error.message);
  return organizationRefusalMessage(status, body);
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}
