import { useCreateRaisedExpert } from "@/app/api/__generated__/endpoints/experts/experts";
import type { CreateRaisedExpertRequest } from "@/app/api/__generated__/models/createRaisedExpertRequest";
import type { RaiseResult } from "@/app/api/__generated__/models/raiseResult";
import { toast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { invalidateExpertRosterQueries } from "@/services/experts/invalidate-experts";
import { useQueryClient } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState, useTransition } from "react";
import {
  failedAttachmentMessage,
  type AttachmentDraft,
} from "./components/AttachmentField/helpers";
import { getExpertLimitCode } from "./helpers";

type Phase = "idle" | "creating" | "leaving" | "left";

interface Args {
  open: boolean;
  /** The chat page has taken over: time to close the dialog. */
  onHandedOver: () => void;
}

export function useCreateExpert({ open, onHandedOver }: Args) {
  const queryClient = useQueryClient();
  const router = useRouter();
  const { mutateAsync: createRaisedExpert, isPending } =
    useCreateRaisedExpert();
  // The latch survives re-renders so a double click cannot fire two POSTs
  // before `isPending` has flipped; it is released again on failure so the
  // user can retry. A success keeps the loader up until the chat page has
  // taken over, rather than a form that could be sent twice.
  const submitLatch = useRef(false);
  const [phase, setPhase] = useState<Phase>("idle");
  const [isNavigating, startNavigation] = useTransition();

  const [wasOpen, setWasOpen] = useState(open);
  if (wasOpen !== open) {
    setWasOpen(open);
    if (open && phase === "left") setPhase("idle");
  }

  // The sidebar's dialog outlives the page change, so nothing unmounts it:
  // it has to close itself once the navigation has landed.
  useEffect(() => {
    if (phase !== "leaving" || isNavigating) return;
    submitLatch.current = false;
    setPhase("left");
    onHandedOver();
  }, [phase, isNavigating, onHandedOver]);

  async function create(
    request: CreateRaisedExpertRequest,
    attachments: AttachmentDraft[],
  ) {
    if (submitLatch.current) return;
    submitLatch.current = true;
    setPhase("creating");
    const activeUserId = useAuthStore.getState().user?.id;
    let accountChanged = false;
    const stopWatchingAccount = useAuthStore.subscribe(({ user }) => {
      if (user?.id !== activeUserId) accountChanged = true;
    });
    try {
      const response = await createRaisedExpert({ data: request });
      if (accountChanged) return;
      const result = response.data as RaiseResult;
      if (result.failed_attachments?.length) {
        toast({
          title: `Created ${request.name}, but some tools didn't attach`,
          description: failedAttachmentMessage(
            result.failed_attachments,
            attachments,
          ),
        });
      }
      // The copilot page only fires the kickoff for an expert it finds in the
      // roster, and the sidebar keeps that roster cached, so refresh it before
      // handing over or the new expert is treated as unknown and the kickoff
      // param is dropped.
      await invalidateExpertRosterQueries(queryClient);
      if (accountChanged) return;
      // kickoff=1 has the expert open the thread itself: introduce who it is,
      // say what it can take on, and start or ask for its first job.
      startNavigation(() => {
        router.push(
          `/copilot?expertId=${encodeURIComponent(result.expert.id)}&kickoff=1`,
        );
      });
      setPhase("leaving");
    } catch (error) {
      submitLatch.current = false;
      setPhase("idle");
      if (!accountChanged) reportFailure(error, request.name);
    } finally {
      stopWatchingAccount();
      if (accountChanged) {
        submitLatch.current = false;
        setPhase("idle");
      }
    }
  }

  return {
    create,
    isCreating: isPending || phase !== "idle",
    isHeldOpen: isPending || phase === "creating" || phase === "leaving",
  };
}

function reportFailure(error: unknown, name: string) {
  if (error instanceof ApiError && error.status === 409) {
    if (getExpertLimitCode(error.response) === "raised_expert_lifetime_limit") {
      toast({
        title: "Expert creation limit reached",
        description:
          "This account has reached its lifetime limit for created Experts. Contact support if you need more capacity.",
        variant: "destructive",
      });
      return;
    }
    toast({
      title: "Your team is full",
      description:
        "You've reached the limit of active experts. Archive one from your team page to create another.",
      variant: "destructive",
    });
    return;
  }
  toast({
    title: `Couldn't create ${name || "your expert"}`,
    description:
      error instanceof ApiError && [400, 422, 503].includes(error.status)
        ? error.message
        : "Something went wrong. Please try again.",
    variant: "destructive",
  });
}
