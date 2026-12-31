"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { RefreshIcon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { ExpertAvatar } from "../ExpertAvatar/ExpertAvatar";
import { listBuiltInPictures } from "./helpers";

interface Props {
  name: string;
  /** The expert's areas, whose pictures come first. */
  categories: string[];
  avatarUrl: string | null;
  /** Why there is nothing else to choose. */
  note: string;
  isSaving: boolean;
  onPick: (url: string) => void;
}

/** One of our own pictures: nothing to upload, and none is made. */
export function BuiltInAvatarPicker({
  name,
  categories,
  avatarUrl,
  note,
  isSaving,
  onPick,
}: Props) {
  // By its address: the list changes with the expert, also while this saves.
  const [picked, setPicked] = useState<string | null>(null);
  const pictures = listBuiltInPictures(categories, avatarUrl);

  function pickNext() {
    const at = picked ? pictures.indexOf(picked) : -1;
    setPicked(pictures[(at + 1) % pictures.length]);
  }

  return (
    <div
      data-slot="built-in-avatar-picker"
      className="flex w-full flex-col items-center gap-4 rounded-2xl border border-border-base bg-canvas p-5"
    >
      <ExpertAvatar name={name} avatarUrl={picked ?? avatarUrl} size={144} />
      <Text variant="small" tone="muted" align="center">
        {note}
      </Text>
      <div className="flex w-full flex-wrap justify-end gap-2">
        <Button
          variant="secondary"
          size="small"
          leadingIcon={RefreshIcon}
          disabled={isSaving}
          onClick={pickNext}
        >
          Another picture
        </Button>
        <Button
          size="small"
          loading={isSaving}
          disabled={picked === null}
          onClick={() => picked && onPick(picked)}
        >
          Use this avatar
        </Button>
      </div>
    </div>
  );
}
