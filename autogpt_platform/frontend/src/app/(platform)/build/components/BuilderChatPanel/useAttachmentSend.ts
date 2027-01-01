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

interface Args {
  sessionId: string | null;
  tenantScope?: UploadTenantScope;
  /** Resolves true once the chat can take a turn, false when it was left. */
  waitForTurn: (sessionId: string) => Promise<boolean>;
  dispatch: (input: SendInput) => void;
  isShown: (sessionId: string) => boolean;
  /** Keeps the text for its own chat, which is no longer on screen. */
  setAside: (sessionId: string, text: string) => void;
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
          wentOut = true;
          dispatch(input);
        },
      });
    } catch (error) {
      // The composer that would put it all back is gone with its chat.
      if (isShown(forSessionId)) throw error;
    }
    if (wentOut) return;
    if (message.text) setAside(forSessionId, message.text);
    toast({
      title: "Message not sent",
      description: message.text
        ? `${leftReason} Its text will be back in its chat's composer; attach the files again.`
        : `${leftReason} Attach the files again to send them.`,
    });
  }

  return { pendingSend, sendFiles };
}
