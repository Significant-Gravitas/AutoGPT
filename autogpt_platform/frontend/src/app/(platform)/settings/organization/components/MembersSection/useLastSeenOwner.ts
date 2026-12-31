"use client";

import { useEffect, useState } from "react";
import { z } from "zod";

import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Key, storage } from "@/services/storage/local-storage";

const ownersSchema = z.record(z.string(), z.string());

interface Args {
  orgId: string;
  members: OrgMemberResponse[];
  currentMember: OrgMemberResponse | null;
}

// Who owned the organization when this browser last showed it to this person.
// Nobody is told that they own it now, so the page says so on their next visit.
export function useLastSeenOwner({ orgId, members, currentMember }: Args) {
  const userId = currentMember?.user_id ?? "";
  const place = `${orgId}:${userId}`;
  const ownerId = members.find((member) => member.is_owner)?.user_id;
  const [kept, setKept] = useState(() => readLastSeen(place));
  const lastSeen = kept.place === place ? kept : readLastSeen(place);
  if (lastSeen !== kept) setKept(lastSeen);
  const seen = lastSeen.ownerId;
  const isNewOwner =
    ownerId === userId && seen !== undefined && seen !== userId;
  const shown = isNewOwner ? undefined : ownerId;
  if (shown && shown !== seen) setKept({ place, ownerId: shown });

  useEffect(() => {
    if (!shown || !userId) return;
    storage.set(
      Key.ORG_OWNERS_LAST_SEEN,
      JSON.stringify({ ...readOwners(), [place]: shown }),
    );
  }, [shown, userId, place]);

  return {
    isNewOwner,
    previousOwner: isNewOwner
      ? members.find((member) => member.user_id === seen)
      : undefined,
    dismiss: () => setKept({ place, ownerId: userId }),
  };
}

function readLastSeen(place: string): { place: string; ownerId?: string } {
  return { place, ownerId: readOwners()[place] };
}

function readOwners() {
  try {
    const stored = storage.get(Key.ORG_OWNERS_LAST_SEEN);
    return ownersSchema.parse(JSON.parse(stored ?? "{}"));
  } catch {
    return {};
  }
}
