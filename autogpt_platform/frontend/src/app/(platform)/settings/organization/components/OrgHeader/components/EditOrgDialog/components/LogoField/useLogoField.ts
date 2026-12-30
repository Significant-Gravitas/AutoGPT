"use client";

import { useEffect, useRef, useState, type ChangeEvent } from "react";

import { usePostV2UploadOrganizationAvatar } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { toast } from "@/components/molecules/Toast/use-toast";

import { useShowSavedOrg } from "../../../../../../useShowSavedOrg";
import { logoProblem } from "./helpers";

interface Args {
  org: OrgResponse;
  onSaved: () => void;
}

export function useLogoField({ org, onSaved }: Args) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const showSavedOrg = useShowSavedOrg(org.id);
  const isShown = useRef(false);
  useEffect(() => {
    isShown.current = true;
    return () => {
      isShown.current = false;
    };
  }, []);
  // Its answers are the hook's, not the call's: they come though the dialog
  // was closed meanwhile.
  const { mutate: uploadLogo, isPending: isUploading } =
    usePostV2UploadOrganizationAvatar({
      mutation: {
        onSuccess: (response) => {
          const { avatar_url } = response.data as OrgResponse;
          showSavedOrg({ avatar_url });
          toast({ title: "Logo saved", variant: "success" });
          onSaved();
        },
        onError: () => {
          if (isShown.current) setProblem("We couldn't save that.");
          else
            toast({
              title: `We couldn't save ${org.name}'s logo.`,
              variant: "destructive",
            });
        },
      },
    });

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    // So that the same file can be chosen again.
    event.target.value = "";
    if (!file) return;
    const found = logoProblem(file);
    setProblem(found);
    if (!found) uploadLogo({ orgId: org.id, data: { file } });
  }

  return {
    fileRef,
    problem,
    isUploading,
    chooseFile: () => fileRef.current?.click(),
    handleFileChange,
  };
}
