"use client";

import { useState } from "react";

import { useAddressParam } from "../../useAddressParam";

// `?edit=1` opens Edit, for links from other pages.
export function useOrgHeader({ isAdmin }: { isAdmin: boolean }) {
  const [edit, setEdit] = useAddressParam("edit");
  const isEditing = isAdmin && edit === "1";
  // A new `key` for each opening starts Edit afresh; while it closes, it
  // keeps what it holds.
  const [last, setLast] = useState({ isEditing, key: 0 });
  if (last.isEditing !== isEditing)
    setLast({ isEditing, key: isEditing ? last.key + 1 : last.key });

  return {
    isEditing,
    editKey: last.key,
    openEdit: () => setEdit("1"),
    closeEdit: () => setEdit(null),
  };
}
