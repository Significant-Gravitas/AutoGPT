import { getV2GetSpecificAgent } from "@/app/api/__generated__/endpoints/store/store";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useState, type Dispatch, type SetStateAction } from "react";
import {
  attachmentKey,
  isHitSelected,
  MAX_ATTACHMENTS,
  toDraft,
  type AttachmentDraft,
  type AttachmentScope,
  type SearchHit,
} from "./helpers";
import { useAttachmentSearch } from "./useAttachmentSearch";

interface Args {
  scope: AttachmentScope;
  attachments: AttachmentDraft[];
  // The form's own state setter: adding waits on a request, so it updates
  // from the list as it is then, not as it was when the row was clicked.
  setAttachments: Dispatch<SetStateAction<AttachmentDraft[]>>;
  // Attachments picked in the form's other field count towards the same cap.
  otherCount: number;
}

export function useAttachmentField({
  scope,
  attachments,
  setAttachments,
  otherCount,
}: Args) {
  const search = useAttachmentSearch(scope);
  const [pendingKey, setPendingKey] = useState<string | null>(null);
  const atCap = otherCount + attachments.length >= MAX_ATTACHMENTS;

  function add(hit: SearchHit, id: string) {
    setAttachments((current) => {
      if (otherCount + current.length >= MAX_ATTACHMENTS) return current;
      if (isHitSelected(current, hit)) return current;
      return [...current, toDraft(hit, id)];
    });
  }

  function removeAttachment(key: string) {
    setAttachments((current) =>
      current.filter((attachment) => attachmentKey(attachment) !== key),
    );
  }

  // Only a marketplace workflow needs resolving: a listing card carries a
  // creator/slug pair, while every other hit already knows its own id.
  async function addHit(hit: SearchHit) {
    if (hit.source === "marketplace" && hit.kind === "workflow") {
      await addMarketplaceWorkflow(hit);
      return;
    }
    add(hit, hit.id);
  }

  async function addMarketplaceWorkflow(hit: SearchHit) {
    if (!hit.creator || !hit.slug || pendingKey) return;
    setPendingKey(hit.key);
    try {
      const details = await getV2GetSpecificAgent(
        hit.creator.toLowerCase(),
        hit.slug,
      );
      if (details.status !== 200) {
        throw new Error("unavailable");
      }
      add(hit, details.data.store_listing_version_id);
    } catch {
      toast({
        title: `Couldn't add ${hit.name}`,
        description: "Something went wrong. Please try again.",
        variant: "destructive",
      });
    } finally {
      setPendingKey(null);
    }
  }

  return {
    ...search,
    attachments,
    pendingKey,
    atCap,
    addHit,
    removeAttachment,
  };
}
