"use client";

import { useState } from "react";

import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import type { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";

export function useOAuthAppsView() {
  const [registering, setRegistering] = useState<APIKeyPermission[] | null>(
    null,
  );
  const [editing, setEditing] = useState<AdminOAuthApp | null>(null);
  const [deleting, setDeleting] = useState<AdminOAuthApp | null>(null);

  function openRegister(scopes: APIKeyPermission[] = []) {
    setRegistering(scopes);
  }

  function closeRegister() {
    setRegistering(null);
  }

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
    registering,
    openRegister,
    closeRegister,
    editing,
    deleting,
    openEdit,
    openDelete,
    closeEdit,
    closeDelete,
  };
}
