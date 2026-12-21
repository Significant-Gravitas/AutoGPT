-- Data step 4 (release D): a workflow's (AgentGraph) owner agrees with its place.
-- A person's row names its person; a team's row lives in that team and names
-- no person; the organization's lives in the org's home. The code
-- (the graph and library modules) already writes rows so; the database now
-- refuses one that isn't.
--
-- Added NOT VALID here and validated in 20261222120300_tenancy_keys_validate:
-- adding a check takes an ACCESS EXCLUSIVE lock on "AgentGraph", held only
-- until this commit, so this reads nothing and is in a file of its own.

-- Fail rather than queue every query on the table behind a long transaction.
SET LOCAL lock_timeout = '2s';

-- From 20261207120000_team_owned_workflows, lines 40-66.

ALTER TABLE "AgentGraph"
    ADD CONSTRAINT "AgentGraph_owner_matches_placement" CHECK (
        ("ownerType" = 'USER' AND "userId" IS NOT NULL)
        OR ("ownerType" = 'TEAM' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NOT NULL)
        OR ("ownerType" = 'ORG' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NULL)
    ) NOT VALID;
