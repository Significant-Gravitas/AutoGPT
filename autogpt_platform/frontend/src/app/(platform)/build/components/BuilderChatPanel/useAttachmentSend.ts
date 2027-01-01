import { useCopilotStreamStore } from "@/app/(platform)/copilot/copilotStreamStore";
import { ReportedSendError } from "@/app/(platform)/copilot/helpers/reportedSendError";
import {
  sendWithAttachments,
  validateAttachments,
  type OutgoingMessage,
} from "@/app/(platform)/copilot/helpers/sendWithAttachments";
import type { SendInput } from "@/app/(platform)/copilot/stream/turnRuntime";
import { toast } from "@/components/molecules/Toast/use-toast";
import type { UploadTenantScope } from "@/lib/direct-upload";

/** Where the text of a message waits whose chat was left before it went out. */
export type KeptIn = "composer" | "its-chat" | "next-chat" | "nowhere";

const WHAT_NOW: Record<KeptIn, string> = {
  composer: "Its text is back in the composer; attach the files again.",
  "its-chat":
    "Its text will be back in its chat's composer; attach the files again.",
  "next-chat":
    "Its text will be in the composer of the next chat you open here; attach the files again.",
  nowhere: "Its text wasn't kept; write it again and attach the files.",
};

interface Args {
  sessionId: string | null;
  tenantScope?: UploadTenantScope;
  /** Resolves true once the chat can take a turn, false when it was left. */
  waitForTurn: (sessionId: string) => Promise<boolean>;
  /** False when another turn has started or the chat was left. */
  dispatch: (sessionId: string, input: SendInput) => boolean;
  isShown: (sessionId: string) => boolean;
  /** Keeps the text of a message whose chat was left, and says where. */
  setAside: (sessionId: string, text: string) => KeptIn;
  /** Why it didn't go out when its chat was left. */
  leftReason: string;
}

/**
 * Sends a panel's message with its files through the copilot page's
 * upload-then-send path, which shows it while they upload. It settles once the
 * message went out, not once it was answered, and rejects when it can't go out:
 * the composer then puts the text and the files back.
 */
export function useAttachmentSend({
  sessionId,
  tenantScope,
  waitForTurn,
  dispatch,
  isShown,
  setAside,
  leftReason,
}: Args) {
  const pendingSend = useCopilotStreamStore((state) =>
    sessionId ? (state.pendingUploadSends[sessionId] ?? null) : null,
  );

  async function sendFiles(forSessionId: string, message: OutgoingMessage) {
    if (!validateAttachments(message))
      throw new ReportedSendError("The files can't be sent");
    let wentOut = false;
    try {
      await sendWithAttachments({
        sessionId: forSessionId,
        message,
        scope: tenantScope,
        waitUntilReady: () => waitForTurn(forSessionId),
        async sendMessage(input) {
          // A held follow-up can start a turn between the wait and this.
          while (!(wentOut = dispatch(forSessionId, input)))
            if (!(await waitForTurn(forSessionId))) return;
        },
      });
    } catch (error) {
      // The composer that would put it all back is gone with its chat.
      if (isShown(forSessionId)) throw error;
    }
    if (wentOut) return;
    const whatNow = message.text
      ? WHAT_NOW[setAside(forSessionId, message.text)]
      : "Attach the files again to send them.";
    toast({
      title: "Message not sent",
      description: `${leftReason} ${whatNow}`,
    });
  }

  return { pendingSend, sendFiles };
}
