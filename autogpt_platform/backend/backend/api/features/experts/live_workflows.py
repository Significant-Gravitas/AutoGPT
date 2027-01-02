"""Which of an expert's installed workflows still exist.

A library agent the owner deletes is a soft delete, so the ``ExpertWorkflow``
row that points at it stays.
"""

import prisma.types

_LIBRARY_AGENT_KEPT: prisma.types.ExpertWorkflowWhereInput = {
    "LibraryAgent": {"is": {"isDeleted": False}}
}

# A template workflow has no LibraryAgent until hired (template rows always
# carry storeListingVersionId), whereas a row whose library agent was deleted
# (or orphaned with both source columns NULL) would link to a page that 404s.
LIVE_WORKFLOWS: prisma.types.ExpertWorkflowWhereInput = {
    "OR": [
        {"libraryAgentId": None, "NOT": [{"storeListingVersionId": None}]},
        _LIBRARY_AGENT_KEPT,
    ]
}

# Stricter, for starting a run: without a library agent there is nothing a run
# could be told to start.
RUNNABLE_WORKFLOWS = _LIBRARY_AGENT_KEPT
