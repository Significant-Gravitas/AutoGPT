---
description: AutoGPT blocks for creating, reading and changing data structures, including lists, dictionaries, spreadsheets and persistent storage.
layout:
  description:
    visible: false
---

# Data
<!-- MANUAL: file_description -->
Blocks for creating, reading, and manipulating data structures including lists, dictionaries, spreadsheets, and persistent storage.
<!-- END MANUAL -->

## Add Note To Collection Row

### What it is
Adds a note to one row of a collection, found by its key or id. Notes are kept with the row, newest first, and are never edited.

### How it works
<!-- MANUAL: how_it_works -->
The row is found in the collection by its key, or by its id. The note is stored with the row as written by this workflow, beside notes from you, Otto and your experts, and shows in the row's view and in what Otto reads about the row. A row keeps its newest 200 notes. A note is never changed afterwards; you can delete one. The block runs only in workflows you made.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| collection | The collection's name. | str | Yes |
| key | The row's value in the key field. | str | No |
| row_id | Or the row's id. | str | No |
| note | The note's text, up to 4,000 characters. | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| note_id | The note's id. | str |
| row_id | The row the note is on. | str |

### Possible use case
<!-- MANUAL: use_case -->
A research workflow runs on each new deal and adds a note with what it found about the company, so the deal's row carries the research next to its values.
<!-- END MANUAL -->

---

## Add To Collection

### What it is
Adds a row to a collection, or with "match on key" updates the row with that key and adds it otherwise. A field the collection lacks is added.

### How it works
<!-- MANUAL: how_it_works -->
The row is checked against the collection's fields: a value is converted where nothing is lost (the text "42" into a number) and the whole row is refused otherwise. A field the collection does not have yet is added, its type read from the value. With match on key, an existing row with the same key is updated field by field: a field is only changed when this value differs from the one the workflow wrote last time, and a cell someone edited by hand keeps their value, with yours offered to them on the page. The block runs only in workflows you made.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| collection | The collection's name; one is made on the first write. | str | Yes |
| row | Field name to value. | Dict[str, Any] | Yes |
| match_on_key | Update the row whose key field holds this row's key. | bool | No |
| create_missing_links | A link to a key no row has adds a row with that key. The linked collection needs a key field. | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| row | The row as stored, with _id. | Dict[str, Any] |
| row_id | The row's id. | str |
| added | True for a new row, False for an update. | bool |
| kept_fields | Fields where a person's edit was kept over this value. | List[str] |

### Possible use case
<!-- MANUAL: use_case -->
A keyword workflow adds each idea to "Content ideas" with match on key, so running it again adds new ideas and keeps the old ones, their drafts and their status.
<!-- END MANUAL -->

---

## Create Collection

### What it is
Declares a collection's fields and key up front, for when types inferred from the first write are not wanted. An existing collection is left as it is.

### How it works
<!-- MANUAL: how_it_works -->
Makes the collection with the fields and types you list and, optionally, a key field whose value names one row. If a collection by that name already exists, it is left as it is and its id is returned.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| name | The collection's name. | str | Yes |
| fields | Each field's name and type: text, number, date, select, multi_select, checkbox, text.url, text.email or text.phone. | List[FieldSpec] | Yes |
| key_field | A field whose value identifies one row: a text, number, text.url, text.email or text.phone field. | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| collection_id | The collection's id. | str |
| created | False when it already existed. | bool |

### Possible use case
<!-- MANUAL: use_case -->
Declare an invoice ledger with a number field for amounts and a select for status before the first invoice arrives, so the first write cannot infer a field as text.
<!-- END MANUAL -->

---

## Create Dictionary

### What it is
Creates a dictionary with the specified key-value pairs. Use this when you know all the values you want to add upfront.

### How it works
<!-- MANUAL: how_it_works -->
This block creates a new dictionary from specified key-value pairs in a single operation. It's designed for cases where you know all the data upfront, rather than building the dictionary incrementally.

The block takes a dictionary input and outputs it as-is, making it useful as a starting point for workflows that need to pass structured data between blocks.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| values | Key-value pairs to create the dictionary with | Dict[str, Any] | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if dictionary creation failed | str |
| dictionary | The created dictionary containing the specified key-value pairs | Dict[str, Any] |

### Possible use case
<!-- MANUAL: use_case -->
**API Request Payloads**: Create complete request body objects with all required fields before sending to an API.

**Configuration Objects**: Build settings dictionaries with predefined values for initializing services or workflows.

**Data Mapping**: Transform input data into a structured format with specific keys expected by downstream blocks.
<!-- END MANUAL -->

---

## Create List

### What it is
Creates a list with the specified values. Use this when you know all the values you want to add upfront. This block can also yield the list in batches based on a maximum size or token limit.

### How it works
<!-- MANUAL: how_it_works -->
This block creates a list from provided values and can optionally chunk it into smaller batches. When max_size is set, the list is yielded in chunks of that size. When max_tokens is set, chunks are sized to fit within token limits for LLM processing.

This batching capability is particularly useful when processing large datasets that need to be split for API limits or memory constraints.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| values | A list of values to be combined into a new list. | List[Any] | Yes |
| max_size | Maximum size of the list. If provided, the list will be yielded in chunks of this size. | int | No |
| max_tokens | Maximum tokens for the list. If provided, the list will be yielded in chunks that fit within this token limit. | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| list | The created list containing the specified values. | List[Any] |

### Possible use case
<!-- MANUAL: use_case -->
**Batch Processing**: Split large datasets into manageable chunks for API calls with rate limits.

**LLM Token Management**: Divide text content into token-limited batches for processing by language models.

**Parallel Processing**: Create batches of work items that can be processed concurrently by multiple blocks.
<!-- END MANUAL -->

---

## Delete Collection Row

### What it is
Deletes one row of a collection by its key or id.

### How it works
<!-- MANUAL: how_it_works -->
Finds the row by its key or its id and deletes it. Deleting a row that is not there is not an error: the output says nothing was deleted. A row that other rows belong to, through a link field that owns them, is deleted only with **With Owned Rows** on, which deletes those rows too; with it off the block stops with an error that says how many rows belong to it.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| collection | The collection's name. | str | Yes |
| key | The row's value in the key field. | str | No |
| row_id | Or the row's id. | str | No |
| with_owned_rows | Also delete the rows that belong to it. | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| deleted | False when no row matched. | bool |

### Possible use case
<!-- MANUAL: use_case -->
Remove a product from a stock list once it is discontinued.
<!-- END MANUAL -->

---

## File Read

### What it is
Reads a file and returns its content as a string, with optional chunking by delimiter and size limits

### How it works
<!-- MANUAL: how_it_works -->
This block reads file content from various sources (URL, data URI, or local path) and returns it as a string. It supports chunking via delimiter (like newlines) or size limits, yielding content in manageable pieces.

Use skip_rows and skip_size to skip header content or initial bytes. When delimiter and limits are set, content is yielded chunk by chunk, enabling processing of large files without loading everything into memory.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| file_input | The file to read from (URL, data URI, or local path) | str (file) | Yes |
| delimiter | Delimiter to split the content into rows/chunks (e.g., '\n' for lines) | str | No |
| size_limit | Maximum size in bytes per chunk to yield (0 for no limit) | int | No |
| row_limit | Maximum number of rows to process (0 for no limit, requires delimiter) | int | No |
| skip_size | Number of characters to skip from the beginning of the file | int | No |
| skip_rows | Number of rows to skip from the beginning (requires delimiter) | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| content | File content, yielded as individual chunks when delimiter or size limits are applied | str |

### Possible use case
<!-- MANUAL: use_case -->
**Log File Processing**: Read and process log files line by line, filtering or transforming each entry.

**Large Document Analysis**: Read large text files in chunks for summarization or analysis without memory issues.

**Data Import**: Read text-based data files and process them row by row for database import.
<!-- END MANUAL -->

---

## Find Collection Rows

### What it is
Finds rows in a collection that meet up to three conditions, sorted, up to a limit; gives the rows as a list, each row on its own, and a count.

### How it works
<!-- MANUAL: how_it_works -->
Reads the rows that meet up to three conditions (is, is not, contains, greater or less than, empty, not empty), sorted on one field, up to a limit of 200. It gives the rows as a list, then each row on its own, and how many rows met the conditions in all.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| collection | The collection's name. | str | Yes |
| conditions | All must hold: is, is_not, contains, gt, lt, gte, lte, empty or not_empty. | List[Condition] | No |
| sort_by | A field to sort on. | str | No |
| sort_direction | Smallest first, or largest first. | "asc" \| "desc" | No |
| limit | At most this many rows. | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| rows | The rows, with _id. | List[Dict[str, Any]] |
| row | Each row, one at a time. | Dict[str, Any] |
| count | How many rows meet the conditions. | int |

### Possible use case
<!-- MANUAL: use_case -->
A morning workflow finds the follow-ups due today that are not done and drafts a message for each.
<!-- END MANUAL -->

---

## Get Collection Row

### What it is
Reads one row of a collection by its key or id.

### How it works
<!-- MANUAL: how_it_works -->
Reads one row by its key or its id. When no row matches, the not found output is set instead of row, so the workflow can branch on it.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| collection | The collection's name. | str | Yes |
| key | The row's value in the key field. | str | No |
| row_id | Or the row's id. | str | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| row | The row, with _id. | Dict[str, Any] |
| not_found | Set when no row matches. | str |

### Possible use case
<!-- MANUAL: use_case -->
Before screening a candidate, look up their profile link to see whether they were screened before.
<!-- END MANUAL -->

---

## JSON Decoder

### What it is
Decodes a JSON string into the value or data structure, it represents, e.g. an object, list, string, or number.

### How it works
<!-- MANUAL: how_it_works -->
This block uses the project's `orjson`-based decoder to parse a JSON-formatted string and safely convert it into native Python data structures. Valid inputs must strictly follow JSON syntax; for example, passing the string `'{"active": true, "val": null}'` will successfully decode into a Python dictionary where JSON's `true` maps to the Python boolean `True` and `null` maps to `None`. 

If the input string is malformed or contains invalid JSON syntax (such as missing quotes or trailing commas), the internal parser throws an exception. The block catches this exception and raises a `ValueError` that aborts the block execution, integrating with the framework's execution error handling. The legacy schema-level error pin is unused. Edge cases like empty strings or deeply nested structures are handled securely, though extremely deep nesting may be limited by standard parsing recursion depths.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| json_str | The JSON string to decode. | str | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| data | The value as decoded from the JSON string. | Data |

### Possible use case
<!-- MANUAL: use_case -->
**API Response Processing**: Parse JSON responses from external APIs into structured data for further processing in your workflow.

**Configuration Loading**: Decode JSON-formatted configuration strings into accessible dictionary settings for your agents.

**Webhook Payload Parsing**: Extract nested fields from incoming JSON webhook payloads for dynamic decision-making.
<!-- END MANUAL -->

---

## JSON Encoder

### What it is
Encodes any value or data structure into a JSON string.

### How it works
<!-- MANUAL: how_it_works -->
This block serializes standard Python structures (like `dict`, `list`, `str`, `int`, `float`, `bool`, and `None`) into a valid JSON string using the project's optimized `orjson`-based encoder. It safely handles nested structures, automatically converting Python equivalents to their JSON counterparts (e.g., `{"a": 1}` remains an object, and `None` is translated to `null`).

Before outputting, the block validates JSON-serializability. If an unsupported type is provided—such as custom objects, `datetime`, or `set`s without custom serialization—it raises a `ValueError` that aborts the block execution, integrating with the framework's execution error handling. The legacy schema-level error pin is unused. For edge cases like large numeric precision or non-serializable types, it is recommended to pre-convert these values into strings or dictionaries before passing them to the encoder.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| data | The data structure/value (object, list, string, etc.) to encode into a JSON string. | Data | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| json_str | The JSON string representation of the input data. | str |

### Possible use case
<!-- MANUAL: use_case -->
**API Request Formatting**: Convert Python dictionaries into JSON strings for POST/PUT request bodies.

**Data Export**: Serialize structured workflow data into JSON format for saving to files or persistent storage.

**Log Structured Data**: Encode complex data structures into JSON strings for structured logging and debugging output.
<!-- END MANUAL -->

---

## Persist Information

### What it is
Persists a key-value pair for use across multiple runs of an agent. Use this when
you need memory that persists between executions, e.g. last-seen state, counters,
accumulated data.

Beware of read->write race conditions for parallel use of the same key.

### How it works
<!-- MANUAL: how_it_works -->
This block stores key-value data that persists across workflow runs. You can scope the persistence to either within_agent (available to all runs of this specific agent) or across_agents (available to all agents for this user).

The stored data remains available until explicitly overwritten, enabling state management and configuration persistence between workflow executions.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| key | Key to store the information under | str | Yes |
| value | Value to store | Value | Yes |
| scope | Scope of persistence: 'within_agent' — shared across all runs of this agent; 'across_agents' — shared across all agents for this user | "within_agent" \| "across_agents" | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| value | Value that was stored | Value |

### Possible use case
<!-- MANUAL: use_case -->
**User Preferences**: Store user settings like preferred language or notification preferences for future runs.

**Progress Tracking**: Save the last processed item ID to resume batch processing where you left off.

**API Token Caching**: Store refreshed API tokens that can be reused across multiple workflow executions.
<!-- END MANUAL -->

---

## Read Spreadsheet

### What it is
Reads CSV and Excel files and outputs the data as a list of dictionaries and individual rows. Excel files are automatically converted to CSV format.

### How it works
<!-- MANUAL: how_it_works -->
This block parses CSV and Excel files, converting each row into a dictionary with column headers as keys. Excel files are automatically converted to CSV format before processing, and follow the same header rules. Every value keeps its own key, so no column overwrites another: a blank header cell becomes `column_<n>` for its position (counting from 1), a repeated header gets `_2`, `_3` and so on (`a,a` gives `a` and `a_2`) while skipping any name another header already has, and a value past the end of the header row is kept under `column_<n>` in every row that has one. Blank lines are not rows, but a row of empty fields (`,`) is kept. A header row whose cells are all empty is still the header, so the first data row stays data.

Configure delimiter, quote character, and escape character for proper CSV parsing. Use skip_rows to ignore headers or initial rows, and skip_columns to exclude unwanted columns from the output. A file without data rows, or skip_rows past its end, gives an empty list.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| contents | The contents of the CSV/spreadsheet data to read | str | No |
| file_input | CSV or Excel file to read from (URL, data URI, or local path). Excel files are automatically converted to CSV | str (file) | No |
| sheet_name | Name of the worksheet to read from an Excel file. Defaults to the first sheet. | str | No |
| delimiter | The delimiter used in the CSV/spreadsheet data | str | No |
| quotechar | The character used to quote fields | str | No |
| escapechar | The character used to escape the delimiter | str | No |
| has_header | Whether the CSV file has a header row | bool | No |
| skip_rows | The number of rows to skip from the start of the file | int | No |
| strip | Whether to strip whitespace from the values | bool | No |
| skip_columns | The columns to skip from the start of the row | List[str] | No |
| produce_singular_result | If True, yield individual 'row' outputs only (can be slow). If False, yield both 'rows' (all data) | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| row | The data produced from each row in the spreadsheet | Dict[str, str] |
| rows | All the data in the spreadsheet as a list of rows | List[Dict[str, str]] |

### Possible use case
<!-- MANUAL: use_case -->
**Data Import**: Import product catalogs, contact lists, or inventory data from spreadsheet exports.

**Report Processing**: Parse generated CSV reports from other systems for analysis or transformation.

**Bulk Operations**: Process spreadsheets of email addresses, user records, or configuration data row by row.
<!-- END MANUAL -->

---

## Retrieve Information

### What it is
Reads back a key-value pair previously saved by PersistInformationBlock.

### How it works
<!-- MANUAL: how_it_works -->
This block retrieves previously stored key-value data for the current user. Specify the key and scope to fetch the corresponding value. If the key doesn't exist, the default_value is returned.

Use within_agent scope for agent-specific data or across_agents for data shared across all user agents.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| key | Key to retrieve the information for | str | Yes |
| scope | Scope of persistence: 'within_agent' — shared across all runs of this agent; 'across_agents' — shared across all agents for this user | "within_agent" \| "across_agents" | No |
| default_value | Default value to return if key is not found | Default Value | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| value | Retrieved value or default value | Value |

### Possible use case
<!-- MANUAL: use_case -->
**Resume Processing**: Retrieve the last processed item ID to continue batch operations from where you left off.

**Load Preferences**: Fetch stored user preferences at workflow start to customize behavior.

**State Restoration**: Retrieve workflow state saved from a previous run to maintain continuity.
<!-- END MANUAL -->

---

## SQL Query

### What it is
Execute a SQL query. Read-only by default for safety -- disable to allow write operations. Supports PostgreSQL, MySQL, and MSSQL via SQLAlchemy.

### How it works
<!-- MANUAL: how_it_works -->
This block connects to a database using discrete host, port, and database fields and executes a SQL query via SQLAlchemy. It validates that the query is a single statement (using sqlparse to prevent SQL injection via multi-statement attacks), enforces SSRF protections on the database host, and returns results as a list of row dictionaries.

By default, only SELECT queries are allowed (read-only mode). The database session is set to read-only and the transaction is always rolled back. Disable the `read_only` option to allow write operations (INSERT, UPDATE, DELETE, CREATE, DROP, etc.).

Supported database types: PostgreSQL, MySQL, and MSSQL.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| database_type | Database engine | "postgres" \| "mysql" \| "mssql" | No |
| host | Database hostname or IP address. Treated as a secret to avoid leaking infrastructure details. Private/internal IPs are blocked (SSRF protection). | str (password) | Yes |
| port | Database port (leave empty for default: PostgreSQL: 5432, MySQL: 3306, MSSQL: 1433) | int | No |
| database | Name of the database to connect to | str | Yes |
| query | SQL query to execute | str | Yes |
| read_only | When enabled (default), only SELECT queries are allowed and the database session is set to read-only mode. Disable to allow write operations (INSERT, UPDATE, DELETE, etc.). | bool | No |
| timeout | Query timeout in seconds (max 120) | int | No |
| max_rows | Maximum number of rows to return (max 10000) | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the query failed | str |
| results | Query results as a list of row dictionaries | List[Dict[str, Any]] |
| columns | Column names from the query result | List[str] |
| row_count | Number of rows returned | int |
| truncated | True when the result set was capped by max_rows, indicating additional rows exist in the database | bool |
| affected_rows | Number of rows affected by a write query (INSERT/UPDATE/DELETE) | int |

### Possible use case
<!-- MANUAL: use_case -->
**Analytics Dashboards**: Query your PostgreSQL or MySQL analytics database to pull daily active user counts, revenue metrics, or funnel data directly into your workflow.

**Data Management**: Run INSERT, UPDATE, or DELETE queries to manage data in your databases as part of automated workflows.

**Schema Management**: Create or modify database tables and indexes as part of provisioning or migration workflows.

**Cross-Database Reporting**: Connect to multiple database types (PostgreSQL, MySQL) within a single workflow to aggregate data from different sources.
<!-- END MANUAL -->

---

## Screenshot Web Page

### What it is
Takes a screenshot of a specified website using ScreenshotOne API

### How it works
<!-- MANUAL: how_it_works -->
This block uses the ScreenshotOne API to capture screenshots of web pages. Configure viewport dimensions, output format, and whether to capture the full page or just the visible area.

Optional features include blocking ads, cookie banners, and chat widgets for cleaner screenshots. Caching can be enabled to improve performance for repeated captures of the same page.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| url | URL of the website to screenshot | str | Yes |
| viewport_width | Width of the viewport in pixels | int | No |
| viewport_height | Height of the viewport in pixels | int | No |
| full_page | Whether to capture the full page length | bool | No |
| format | Output format (png, jpeg, webp) | "png" \| "jpeg" \| "webp" | No |
| block_ads | Whether to block ads | bool | No |
| block_cookie_banners | Whether to block cookie banners | bool | No |
| block_chats | Whether to block chat widgets | bool | No |
| cache | Whether to enable caching | bool | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| image | The screenshot image data | str (file) |

### Possible use case
<!-- MANUAL: use_case -->
**Visual Documentation**: Capture screenshots of web pages for documentation, reports, or archives.

**Competitive Monitoring**: Regularly screenshot competitor websites to track design and content changes.

**Visual Testing**: Capture page renders for visual regression testing or design verification workflows.
<!-- END MANUAL -->

---

## Update Collection Row

### What it is
Changes the named fields of one row in a collection, found by its key or id.

### How it works
<!-- MANUAL: how_it_works -->
Changes only the fields you name on the row found by its key or its id, and leaves the others. As with adding, a cell someone edited by hand keeps their value when yours differs from what the workflow wrote last.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| collection | The collection's name. | str | Yes |
| key | The row's value in the key field. | str | No |
| row_id | Or the row's id. | str | No |
| values | Field name to new value. | Dict[str, Any] | Yes |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| row | The row as stored, with _id. | Dict[str, Any] |
| row_id | The row's id. | str |

### Possible use case
<!-- MANUAL: use_case -->
After a post goes out, set its status to Posted and record the date on that keyword's row.
<!-- END MANUAL -->

---
