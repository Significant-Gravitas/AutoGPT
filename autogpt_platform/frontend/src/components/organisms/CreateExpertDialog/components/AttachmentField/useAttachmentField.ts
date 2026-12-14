import { getV2GetSpecificAgent } from "@/app/api/__generated__/endpoints/store/store";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useState, type Dispatch, type SetStateAction } from "react";
import {
  attachmentKey,
  hitsMatch,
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
  // The form's own setter: adding waits on a request, so it updates from the
  // list as it is then, and the form turns down an addition past the cap it
  // shares with the other field.
  setAttachments: Dispatch<SetStateAction<AttachmentDraft[]>>;
  // What the other field holds, to show the shared cap as reached.
  otherCount: number;
}

export function useAttachmentField({
  scope,
  attachments,
  setAttachments,
  otherCount,
}: Args) {
  const search = useAttachmentSearch(scope);
  // Several can be on their way at once: choosing is a matter of ticking rows,
  // and a second tick should not wait for the first to come back.
  const [pendingKeys, setPendingKeys] = useState<string[]>([]);
  const atCap = otherCount + attachments.length >= MAX_ATTACHMENTS;

  function add(hit: SearchHit, id: string) {
    setAttachments((current) => {
      if (isHitSelected(current, hit)) return current;
      return [...current, toDraft(hit, id)];
    });
  }

  function removeAttachment(key: string) {
    setAttachments((current) =>
      current.filter((attachment) => attachmentKey(attachment) !== key),
    );
  }

  // A skill uploaded from the picker is in the library by now, so it is
  // chosen straight away rather than left for the user to find in the list.
  function addUploadedSkill(name: string) {
    setAttachments((current) => {
      const isChosen = current.some(
        (attachment) =>
          attachment.kind === "skill" &&
          attachment.source === "library" &&
          attachment.id.toLowerCase() === name.toLowerCase(),
      );
      if (isChosen) return current;
      return [...current, { kind: "skill", source: "library", id: name, name }];
    });
  }

  async function toggleHit(hit: SearchHit) {
    const chosen = attachments.find((attachment) => hitsMatch(attachment, hit));
    if (chosen) {
      removeAttachment(attachmentKey(chosen));
      return;
    }
    await addHit(hit);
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
    if (!hit.creator || !hit.slug || pendingKeys.includes(hit.key)) return;
    setPendingKeys((keys) => [...keys, hit.key]);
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
      setPendingKeys((keys) => keys.filter((key) => key !== hit.key));
    }
  }

  return {
    ...search,
    attachments,
    pendingKeys,
    atCap,
    toggleHit,
    addUploadedSkill,
    removeAttachment,
  };
}
