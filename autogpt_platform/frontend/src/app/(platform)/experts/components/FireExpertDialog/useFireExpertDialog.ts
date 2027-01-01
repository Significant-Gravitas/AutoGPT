import { useArchiveExpert } from "@/services/experts/scoped-mutations";
import { useGetExpertDetachPreview } from "@/services/experts/scoped-queries";
import { okData } from "@/app/api/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { forgetFiredExpert } from "@/services/experts/invalidate-experts";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { useQueryClient } from "@tanstack/react-query";

interface Args {
  expertId: string;
  expertName: string;
  open: boolean;
  onClose: () => void;
  onFired?: () => void;
}

export function useFireExpertDialog({
  expertId,
  expertName,
  open,
  onClose,
  onFired,
}: Args) {
  const queryClient = useQueryClient();
  const words = useExpertsLabels();

  const previewQuery = useGetExpertDetachPreview(expertId, {
    query: { enabled: open, select: (res) => okData(res) ?? null },
  });

  const { mutate, isPending: isFiring } = useArchiveExpert({
    mutation: {
      onSuccess: () => {
        toast({
          title: `${expertName} was fired`,
          description: `You can re-hire ${expertName} anytime from the marketplace.`,
        });
        onClose();
        onFired?.();
        forgetFiredExpert(queryClient, expertId);
      },
      onError: () => {
        toast({
          title: `Could not fire ${expertName}`,
          description: `${words.stillHired(expertName)} Please try again.`,
          variant: "destructive",
        });
      },
    },
  });

  function handleFire() {
    // Any in-flight preview blocks firing, including a manual retry with
    // cached data. A failed, settled preview remains informational and does
    // not hard-block the destructive action.
    if (previewQuery.isFetching) return;
    mutate({ expertId });
  }

  return {
    preview: previewQuery.data ?? null,
    isPreviewLoading: previewQuery.isFetching,
    isPreviewError: previewQuery.isError,
    isPreviewReady: previewQuery.isSuccess,
    retryPreview: previewQuery.refetch,
    isFiring,
    handleFire,
  };
}
