import { useQuery } from "@tanstack/react-query";
import { router, useNavigation, type Href } from "expo-router";
import { useRef, useState } from "react";
import { Alert } from "react-native";

import { firstChatAfterHire } from "@/features/marketplace/openExpertChat";
import { avatarSource } from "@/features/team/helpers";
import {
  createExpert,
  expertKeys,
  listStarterSkills,
  starterSkillKeys,
} from "@/lib/api/experts";
import { expertTint } from "@/lib/expertPalette";
import { isSessionGone, queryClient, signOut } from "@/lib/session";

import {
  canCreate,
  createErrorMessage,
  createExpertBody,
  DEFAULT_FAMILY,
  defaultAvatarPath,
  type Family,
  starterSkillsFor,
} from "./helpers";

export function useCreateExpert() {
  const [name, setName] = useState("");
  const [family, setFamily] = useState<Family>(DEFAULT_FAMILY);
  // Shown only: the server attaches the area's skills whether or not this loads.
  const starterSkills = useQuery({
    queryKey: starterSkillKeys.list,
    queryFn: listStarterSkills,
  });
  const [isCreating, setIsCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // State lands a render late; the ref stops a second tap in the same frame.
  const isCreatingRef = useRef(false);
  const navigation = useNavigation();
  const avatarPath = defaultAvatarPath(family, name);
  const skills = starterSkillsFor(starterSkills.data, family);

  function close() {
    if (router.canGoBack()) router.back();
    else router.navigate("/team");
  }

  // This screen stays mounted in the drawer: someone who closed it while the
  // expert was being made stays where they went.
  function replaceIfStillHere(href: Href) {
    if (navigation.isFocused()) router.replace(href);
  }

  async function openChatWith(expertID: string | undefined) {
    if (!expertID) {
      replaceIfStillHere("/team");
      return;
    }
    // The server starts the chat with the expert's hello, as it does for a hire.
    replaceIfStillHere(`/chat/${await firstChatAfterHire(expertID)}`);
  }

  async function create() {
    if (isCreatingRef.current || !canCreate(name)) return;
    isCreatingRef.current = true;
    setIsCreating(true);
    setError(null);
    let expertID: string | undefined;
    try {
      const result = await createExpert(createExpertBody({ name, family }));
      expertID = result.expert?.id;
      const failedSkillNames = result.failed_attachments
        ?.filter((attachment) => attachment.kind === "skill")
        .map(({ id }) => skills.find((skill) => skill.slug === id)?.title ?? id);
      if (failedSkillNames?.length && navigation.isFocused()) {
        Alert.alert("Some starter skills weren’t added", failedSkillNames.join("\n"));
      }
      await queryClient.invalidateQueries({ queryKey: expertKeys.list });
      await openChatWith(expertID);
    } catch (caught) {
      if (isSessionGone(caught)) {
        void signOut();
      } else if (expertID) {
        // The expert exists; only its first chat failed to open.
        replaceIfStillHere("/team");
      } else {
        setError(createErrorMessage(caught));
      }
    } finally {
      isCreatingRef.current = false;
      setIsCreating(false);
    }
  }

  return {
    name,
    setName,
    family,
    setFamily,
    skills,
    previewSource: avatarSource({ avatar_url: avatarPath }),
    previewTint: expertTint({ avatarUrl: avatarPath, categories: [family] }),
    canCreate: canCreate(name),
    isCreating,
    error,
    create,
    close,
  };
}
