import {
  getListCollectionViewsQueryKey,
  useDeleteCollectionView,
  useSaveCollectionView,
  useUpdateCollectionView,
} from "@/app/api/__generated__/endpoints/collections/collections";
import type { CollectionView } from "@/app/api/__generated__/models/collectionView";
import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useQueryClient } from "@tanstack/react-query";

interface Args {
  collectionID: string;
  spec: ViewSpec;
  view: CollectionView | null;
  open(view: CollectionView | null): void;
}

export function useViewTabs({ collectionID, spec, view, open }: Args) {
  const queryClient = useQueryClient();
  const { toast } = useToast();
  const save = useSaveCollectionView();
  const update = useUpdateCollectionView();
  const remove = useDeleteCollectionView();

  // undefined when the write failed; null when it succeeded with nothing to read, as a delete does.
  async function settle(
    write: () => Promise<{ status: number; data: unknown }>,
  ): Promise<CollectionView | null | undefined> {
    try {
      const response = await write();
      if (response.status >= 300) throw new Error(detailOf(response.data));
      await queryClient.invalidateQueries({
        queryKey: getListCollectionViewsQueryKey(collectionID),
      });
      return response.status === 200 ? (response.data as CollectionView) : null;
    } catch (error) {
      toast({
        title: "Couldn't save the view",
        description: error instanceof Error ? error.message : undefined,
        variant: "destructive",
      });
      return undefined;
    }
  }

  return {
    isSaving: save.isPending || update.isPending,
    async saveAs(name: string) {
      const saved = await settle(() =>
        save.mutateAsync({
          collectionId: collectionID,
          data: { ...spec, name },
        }),
      );
      if (saved) open(saved);
      return Boolean(saved);
    },
    async updateView(name?: string) {
      if (!view) return false;
      const saved = await settle(() =>
        update.mutateAsync({
          collectionId: collectionID,
          viewId: view.id,
          data: { ...spec, name: name ?? view.name },
        }),
      );
      if (saved) open(saved);
      return Boolean(saved);
    },
    async deleteView() {
      if (!view) return;
      const deleted = await settle(() =>
        remove.mutateAsync({ collectionId: collectionID, viewId: view.id }),
      );
      if (deleted !== undefined) open(null);
    },
  };
}

function detailOf(data: unknown) {
  const detail = (data as { detail?: unknown } | null)?.detail;
  return typeof detail === "string" ? detail : "Try again in a moment.";
}
