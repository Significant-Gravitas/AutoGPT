-- The MCP server's tools now need Share Run (share_run and unshare_run), and an
-- MCP client asks for every permission the tools need when it signs in. An app
-- may only ask for the permissions stored on it, so an app with no owner (a
-- client that registered itself, or one its metadata document identifies)
-- stored before then would be refused at its next sign-in. Each such app that
-- holds every permission the tools needed before may now ask for Share Run
-- too. Apps with an owner are left to an admin (Admin > OAuth Apps), and an
-- app stored with fewer permissions, such as the Local PC app, is left as it is.
UPDATE "OAuthApplication"
SET "scopes" = array_append("scopes", 'SHARE_RUN'::"APIKeyPermission")
WHERE "ownerId" IS NULL
  AND NOT ('SHARE_RUN'::"APIKeyPermission" = ANY ("scopes"))
  AND "scopes" @> ARRAY[
    'READ_CREDITS',
    'READ_FILES',
    'READ_LIBRARY',
    'READ_RUN',
    'READ_SCHEDULE',
    'RUN_AGENT',
    'WRITE_FILES',
    'WRITE_GRAPH',
    'WRITE_LIBRARY',
    'WRITE_SCHEDULE'
  ]::"APIKeyPermission"[];
