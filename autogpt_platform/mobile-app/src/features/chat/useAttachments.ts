import * as Crypto from "expo-crypto";
import { useRef, useState } from "react";

import { ApiError } from "@/lib/api/client";
import { uploadSessionFile } from "@/lib/api/workspace";
import { sessionMark } from "@/lib/auth/token";

import {
  admitPicks,
  CAMERA_BLOCKED_MESSAGE,
  isTooLarge,
  MAX_ATTACHMENTS,
  readyFiles,
  TOO_LARGE_MESSAGE,
  TOO_MANY_MESSAGE,
  UPLOAD_FAILED_MESSAGE,
  uploadErrorMessage,
  type Attachment,
  type PickedFile,
} from "./attachmentHelpers";
import {
  CameraBlockedError,
  chooseAttachSource,
  pickFrom,
  shrinkPhoto,
} from "./pickFiles";

// `session` is the sign-in the item was picked under.
type Item = Attachment & PickedFile & { session: string | null };

/** A file already in the workspace, handed over to send with the next message. */
interface UploadedFile {
  id: string;
  name: string;
  isImage: boolean;
}

/** Files picked for the next message; each uploads at once, into the chat's folder when there is a chat. */
export function useAttachments(sessionID: string | null, initial: UploadedFile[] = []) {
  const [items, setItems] = useState<Item[]>(() => initial.map(uploadedItem));
  const [notice, setNoticeState] = useState<{ message: string } | null>(null);
  // Ids still in the list; a removed or cleared item must not upload.
  const active = useRef(new Set<string>());

  function setNotice(message: string | null) {
    setNoticeState(message === null ? null : { message });
  }

  // Nor may one picked before a sign-out, which would land in the next account.
  function stillWanted(item: Item) {
    return active.current.has(item.id) && sessionMark() === item.session;
  }

  function update(id: string, patch: Partial<Item>) {
    // A removed or sent item is gone from the list, so a late result is dropped.
    setItems((prev) =>
      prev.map((item) => (item.id === id ? { ...item, ...patch } : item)),
    );
  }

  // The chip reads "uploading" while a photo shrinks too, so nothing sends early.
  async function upload(item: Item) {
    const file = await prepare(item);
    if (file && stillWanted(item)) await send(item.id, file);
  }

  /** The file to send: a photo once shrunk, or null when it can't go. */
  async function prepare(item: Item): Promise<PickedFile | null> {
    update(item.id, { status: "uploading", error: undefined });
    let file: PickedFile = item;
    if (item.shrinkFirst) {
      try {
        file = await shrinkPhoto(item);
      } catch {
        update(item.id, { status: "failed", error: UPLOAD_FAILED_MESSAGE });
        return null;
      }
      const { name, uri, mimeType, size, shrinkFirst } = file;
      update(item.id, { name, uri, mimeType, size, shrinkFirst });
    }
    if (isTooLarge(file)) {
      update(item.id, { status: "failed", error: TOO_LARGE_MESSAGE });
      return null;
    }
    return file;
  }

  async function send(id: string, file: PickedFile) {
    try {
      const uploaded = await uploadSessionFile(sessionID, file);
      update(id, { status: "ready", fileID: uploaded.file_id });
    } catch (error) {
      const message =
        error instanceof ApiError
          ? uploadErrorMessage(error.status, error.message)
          : uploadErrorMessage(null);
      update(id, { status: "failed", error: message });
    }
  }

  async function attach() {
    const selection = active.current;
    const source = await chooseAttachSource();
    if (!source || selection !== active.current) return;
    const room = MAX_ATTACHMENTS - items.length;
    if (room <= 0) {
      setNotice(TOO_MANY_MESSAGE);
      return;
    }
    let picked: PickedFile[];
    try {
      picked = await pickFrom(source, room);
    } catch (error) {
      if (selection !== active.current) return;
      setNotice(
        error instanceof CameraBlockedError ? CAMERA_BLOCKED_MESSAGE : null,
      );
      return;
    }
    if (selection !== active.current) return;
    const { accepted, notice: limitNotice } = admitPicks(items.length, picked);
    setNotice(limitNotice);
    const fresh: Item[] = accepted.map((file) => ({
      ...file,
      id: Crypto.randomUUID(),
      status: "uploading",
      session: sessionMark(),
    }));
    for (const item of fresh) active.current.add(item.id);
    setItems((prev) => [...prev, ...fresh]);
    // Photos shrink in turn, so the phone decodes one at a time; uploads overlap.
    for (const item of fresh) {
      if (!stillWanted(item)) continue;
      const file = await prepare(item);
      if (file && stillWanted(item)) void send(item.id, file);
    }
  }

  function retry(id: string) {
    const item = items.find((entry) => entry.id === id);
    if (item?.status === "failed") void upload(item);
  }

  function remove(id: string) {
    setNotice(null);
    active.current.delete(id);
    setItems((prev) => prev.filter((item) => item.id !== id));
  }

  function replace(files: UploadedFile[]) {
    setNotice(null);
    active.current = new Set();
    setItems(files.slice(0, MAX_ATTACHMENTS).map(uploadedItem));
  }

  function clear() {
    replace([]);
  }

  function clearSubmitted() {
    const submitted = new Set(items.map((item) => item.id));
    for (const id of submitted) active.current.delete(id);
    setItems((current) => current.filter((item) => !submitted.has(item.id)));
    setNoticeState((current) => (current === notice ? null : current));
  }

  const failure = items.find((item) => item.status === "failed")?.error;

  return {
    attachments: items as Attachment[],
    readyFiles: readyFiles(items),
    message: notice?.message ?? failure ?? null,
    attach,
    replace,
    retry,
    remove,
    clear,
    clearSubmitted,
  };
}

function uploadedItem(file: UploadedFile): Item {
  return {
    id: Crypto.randomUUID(),
    name: file.name,
    isImage: file.isImage,
    status: "ready",
    fileID: file.id,
    uri: "",
    mimeType: "",
    session: sessionMark(),
  };
}
