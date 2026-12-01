"use client";

import { useState } from "react";

import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";

export function useOAuthAppsView() {
  const [isRegisterOpen, setRegisterOpen] = useState(false);
  const [editing, setEditing] = useState<AdminOAuthApp | null>(null);
  const [deleting, setDeleting] = useState<AdminOAuthApp | null>(null);

  function openEdit(app: AdminOAuthApp) {
    setEditing(app);
  }

  function openDelete(app: AdminOAuthApp) {
    setDeleting(app);
  }

  function closeEdit() {
    setEditing(null);
  }

  function closeDelete() {
    setDeleting(null);
  }

  return {
    isRegisterOpen,
    setRegisterOpen,
    editing,
    deleting,
    openEdit,
    openDelete,
    closeEdit,
    closeDelete,
  };
}
