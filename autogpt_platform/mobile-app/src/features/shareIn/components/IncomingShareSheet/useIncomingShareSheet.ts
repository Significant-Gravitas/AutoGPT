import { useQuery } from "@tanstack/react-query";
import { useLayoutEffect, useRef, useState } from "react";

import {
  admitPicks,
  type Attachment,
} from "@/features/chat/attachmentHelpers";
import { PLAN_REQUIRED_MESSAGE } from "@/features/chat/chatErrors";
import { openHome } from "@/features/home/openHome";
import { startChat } from "@/features/home/startChat";
import { ApiError } from "@/lib/api/client";
import { expertKeys, listExperts } from "@/lib/api/experts";
import { isSessionGone, sessionGeneration, signOut } from "@/lib/session";

import {
  NOTHING_TO_SEND_MESSAGE,
  SEND_FAILED_MESSAGE,
  shareMessage,
  type SharedContent,
} from "../../helpers";
import { discardSharedCopies } from "../../sharedCopies";
import { uploadShared, type UploadedFile } from "../../uploadShared";

type Upload =
  | { status: "uploading" }
  | { status: "ready"; file: UploadedFile }
  | { status: "failed" };

export type SendResult = "interrupted" | void;

export function useIncomingShareSheet(content: SharedContent, onDone: () => void) {
  // null is Otto.
  const [recipientID, setRecipientID] = useState<string | null>(null);
  const [note, setNote] = useState("");
  // By file URI, so a retry sends only what didn't go.
  const [uploads, setUploads] = useState<Record<string, Upload>>({});
  const [error, setError] = useState<string | null>(null);
  const [isSending, setIsSending] = useState(false);
  // State lands a render late; the ref stops a second tap in the same frame.
  const isSendingRef = useRef(false);
  const mounted = useRef(false);
  useLayoutEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  const experts = useQuery({ queryKey: expertKeys.list, queryFn: listExperts });
  const { accepted, notice } = admitPicks(0, content.files);
  const hasSomething = content.text !== null || accepted.length > 0;

  const attachments: Attachment[] = accepted.map((file) => ({
    id: file.uri,
    name: file.name,
    isImage: file.isImage,
    status: chipStatus(uploads[file.uri]),
  }));

  function setUpload(uri: string, upload: Upload) {
    setUploads((prev) => ({ ...prev, [uri]: upload }));
  }

  function uploadedFiles() {
    return accepted.flatMap((file) => {
      const upload = uploads[file.uri];
      return upload?.status === "ready" ? [upload.file] : [];
    });
  }

  /** Every file uploaded, or null when one couldn't go. */
  async function uploadAll(isCurrent: () => boolean) {
    const done: UploadedFile[] = [];
    let failure: string | null = null;
    for (const file of accepted) {
      const known = uploads[file.uri];
      if (known?.status === "ready") {
        done.push(known.file);
        continue;
      }
      setUpload(file.uri, { status: "uploading" });
      const result = await uploadShared(file, isCurrent);
      if (!result || !isCurrent()) return null;
      if (result.ok) {
        setUpload(file.uri, { status: "ready", file: result.file });
        done.push(result.file);
      } else {
        setUpload(file.uri, { status: "failed" });
        failure ??= result.error;
      }
    }
    if (failure) setError(failure);
    return failure ? null : done;
  }

  async function send(): Promise<SendResult> {
    if (!mounted.current || !hasSomething || isSendingRef.current) return;
    const generation = sessionGeneration();
    const isCurrent = () => mounted.current && sessionGeneration() === generation;
    isSendingRef.current = true;
    setIsSending(true);
    setError(null);
    try {
      const files = await uploadAll(isCurrent);
      if (!isCurrent()) return "interrupted";
      if (!files) return;
      await startChat(
        shareMessage(note, content.text),
        recipientID ?? undefined,
        files.map(({ id, name }) => ({ id, name })),
      );
      if (isCurrent()) finish();
    } catch (caught) {
      if (!isCurrent()) return "interrupted";
      if (isSessionGone(caught)) {
        void signOut();
        return;
      }
      setError(
        caught instanceof ApiError && caught.status === 402
          ? PLAN_REQUIRED_MESSAGE
          : SEND_FAILED_MESSAGE,
      );
    } finally {
      isSendingRef.current = false;
      if (isCurrent()) setIsSending(false);
    }
  }

  /** Finishes in the app: Home, with the message and the files that uploaded. */
  function openInApp() {
    if (!mounted.current || isSendingRef.current) return;
    openHome(recipientID, {
      text: shareMessage(note, content.text),
      files: uploadedFiles(),
    });
    finish();
  }

  function close() {
    if (mounted.current && !isSendingRef.current) finish();
  }

  function finish() {
    discardSharedCopies(content.files);
    onDone();
  }

  return {
    experts: experts.data ?? [],
    recipientID,
    selectRecipient: setRecipientID,
    note,
    setNote,
    text: content.text,
    attachments,
    message: error ?? notice ?? (hasSomething ? null : NOTHING_TO_SEND_MESSAGE),
    canSend: hasSomething && !isSending,
    isSending,
    // Offered once the sheet couldn't send, as the way to finish in the app.
    canOpenInApp:
      !isSending &&
      (error !== null || (notice !== null && shareMessage(note, content.text) !== "")),
    send,
    openInApp,
    close,
  };
}

// A file waiting to go shows as a plain chip.
function chipStatus(upload: Upload | undefined): Attachment["status"] {
  if (upload?.status === "uploading") return "uploading";
  if (upload?.status === "failed") return "failed";
  return "ready";
}
