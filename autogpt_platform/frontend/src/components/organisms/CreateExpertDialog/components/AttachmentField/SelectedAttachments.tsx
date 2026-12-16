"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { attachmentKey, type AttachmentDraft } from "./helpers";

interface Props {
  attachments: AttachmentDraft[];
  onRemove: (key: string) => void;
}

export function SelectedAttachments({ attachments, onRemove }: Props) {
  if (attachments.length === 0) return null;
  return (
    <ul aria-label="Added" className="flex flex-wrap gap-2">
      {attachments.map((attachment) => (
        <li key={attachmentKey(attachment)}>
          <Button
            type="button"
            variant="outline"
            size="xs"
            aria-label={`Remove ${attachment.name}`}
            rightIcon={<Icon icon={Cancel01Icon} size={12} aria-hidden />}
            onClick={() => onRemove(attachmentKey(attachment))}
          >
            {attachment.name}
          </Button>
        </li>
      ))}
    </ul>
  );
}
