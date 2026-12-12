"use client";

import { Link } from "@/components/atoms/Link/Link";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { withFeatureFlag } from "@/services/feature-flags/with-feature-flag";
import { useParams, useRouter } from "next/navigation";
import { RowView } from "../../../components/RowView/RowView";
import { rowHref } from "../../../components/RowView/helpers";

function RowPage() {
  const { id, rowId } = useParams<{ id: string; rowId: string }>();
  const router = useRouter();
  return (
    <main className="mx-auto flex w-full max-w-3xl flex-col gap-4 p-4 sm:p-6">
      <Link href={`/collections/${id}`}>Back to the collection</Link>
      <RowView
        collectionID={id}
        rowID={rowId}
        onOpenRow={(collectionID, rowID) =>
          router.push(rowHref(collectionID, rowID))
        }
      />
    </main>
  );
}

export default withFeatureFlag(RowPage, Flag.COLLECTIONS);
