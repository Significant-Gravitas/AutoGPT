import {
  getGetV2GetAutoRoutingQueryKey,
  useGetV2GetAutoRouting,
  usePutV2SetAutoRoutingSetting,
} from "@/app/api/__generated__/endpoints/chat/chat";
import { okData } from "@/app/api/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";

/** The person's switch for sending a first message to the expert it fits.
 *  `isAvailable` is false while the feature is off for them. */
export function useAutoRoutingSetting() {
  const queryClient = useQueryClient();
  const { data } = useGetV2GetAutoRouting({ query: { select: okData } });
  const { mutateAsync, isPending } = usePutV2SetAutoRoutingSetting();

  async function setEnabled(enabled: boolean) {
    try {
      const response = await mutateAsync({ data: { enabled } });
      queryClient.setQueryData(getGetV2GetAutoRoutingQueryKey(), response);
      return true;
    } catch {
      toast({
        title: enabled
          ? "Couldn't turn on automatic routing"
          : "Couldn't turn off automatic routing",
        description: "Nothing changed. Try again.",
        variant: "destructive",
      });
      return false;
    }
  }

  return {
    isAvailable: data?.available === true,
    isEnabled: data?.enabled === true,
    isSaving: isPending,
    setEnabled,
  };
}
