import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import LibraryImportDialog from "../LibraryImportDialog/LibraryImportDialog";
import { LibrarySearchBar } from "../LibrarySearchBar/LibrarySearchBar";

interface Props {
  setSearchTerm: (value: string) => void;
  isImportOpen: boolean;
  onImportOpenChange: (open: boolean) => void;
}

export function LibraryActionHeader({
  setSearchTerm,
  isImportOpen,
  onImportOpenChange,
}: Props) {
  const { stoppedPlan } = useOrgWork();

  return (
    <div className="flex flex-col gap-3 md:mx-auto md:mb-7 md:w-fit">
      <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-center">
        <div className="order-2 flex items-center justify-center max-md:group-has-data-[slot=library-empty-state]/library:hidden md:order-1">
          <LibrarySearchBar setSearchTerm={setSearchTerm} />
        </div>
        <div className="order-1 flex items-center justify-between md:order-2">
          <LibraryImportDialog
            isOpen={isImportOpen}
            onOpenChange={onImportOpenChange}
          />
        </div>
      </div>
      {/* As wide as the row over it, whatever it says. */}
      {stoppedPlan ? (
        <div className="md:w-0 md:min-w-full">
          <PlanLine />
        </div>
      ) : null}
    </div>
  );
}
