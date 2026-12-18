import { useFilterCollectionFromText } from "@/app/api/__generated__/endpoints/collections/collections";
import type { Condition } from "@/app/api/__generated__/models/condition";
import type { FilterFromText } from "@/app/api/__generated__/models/filterFromText";
import type { ViewSpec } from "@/app/api/__generated__/models/viewSpec";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useState } from "react";

export const MAX_FILTERS = 3;

interface Args {
  collectionID: string;
  spec: ViewSpec;
  onChange(change: Partial<ViewSpec>): void;
}

export function useFilterBar({ collectionID, spec, onChange }: Args) {
  const { toast } = useToast();
  const [text, setText] = useState("");
  const [leftOut, setLeftOut] = useState<string[]>([]);
  const fromText = useFilterCollectionFromText();
  const conditions = spec.conditions ?? [];

  async function fill() {
    const asked = text.trim();
    if (!asked || fromText.isPending) return;
    try {
      const response = await fromText.mutateAsync({
        collectionId: collectionID,
        data: { text: asked },
      });
      if (response.status !== 200) throw new Error(String(response.status));
      const answer = response.data as FilterFromText;
      onChange({
        conditions: answer.conditions ?? [],
        sort: answer.sort ?? spec.sort ?? null,
      });
      setLeftOut(answer.left_out ?? []);
    } catch (error) {
      const limited = error instanceof ApiError && error.status === 429;
      toast({
        title: limited
          ? "You've reached this hour's limit on filling filters"
          : "Otto couldn't fill the filters just now",
        description: limited
          ? "Ask Otto again next hour, or set them with + Filter."
          : "Try again, or set them with + Filter.",
        variant: "destructive",
      });
    }
  }

  return {
    text,
    setText,
    leftOut,
    fill,
    isFilling: fromText.isPending,
    add(condition: Condition) {
      onChange({ conditions: [...conditions, condition] });
    },
    remove(index: number) {
      onChange({ conditions: conditions.filter((_, i) => i !== index) });
      setLeftOut([]);
    },
  };
}
