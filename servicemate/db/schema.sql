-- Owner: M1 (business tables), M3 (memory/session tables)
CREATE TABLE IF NOT EXISTS customers (customer_id TEXT PRIMARY KEY, name TEXT, phone TEXT);  -- synthetic only
CREATE TABLE IF NOT EXISTS appliances (appliance_id TEXT PRIMARY KEY, customer_id TEXT, type TEXT, brand TEXT, purchase_date TEXT);
CREATE TABLE IF NOT EXISTS warranties (appliance_id TEXT PRIMARY KEY, start_date TEXT, end_date TEXT, plan TEXT);
CREATE TABLE IF NOT EXISTS technicians (tech_id TEXT PRIMARY KEY, name TEXT, skills TEXT);
CREATE TABLE IF NOT EXISTS slots (slot_id TEXT PRIMARY KEY, tech_id TEXT, date TEXT, time_window TEXT, booked INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS visits (visit_id TEXT PRIMARY KEY, customer_id TEXT, appliance_id TEXT, slot_id TEXT,
                                   issue TEXT, status TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS idempotency (key TEXT PRIMARY KEY, result_json TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS pending_actions (token TEXT PRIMARY KEY, customer_id TEXT, tool TEXT, args_json TEXT,
                                            expires_at TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS agent_runs (run_id TEXT, step INTEGER, scratchpad_json TEXT, status TEXT);  -- restart/resume
CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, customer_id TEXT, state_json TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS state_history (session_id TEXT, turn INTEGER, state_json TEXT);
CREATE TABLE IF NOT EXISTS memories (customer_id TEXT, key TEXT, value TEXT, category TEXT, importance REAL,
                                     consent INTEGER, created_at TEXT, updated_at TEXT, source_session TEXT,
                                     PRIMARY KEY (customer_id, key));
CREATE TABLE IF NOT EXISTS memory_embeddings (customer_id TEXT, key TEXT, vector BLOB, PRIMARY KEY (customer_id, key));
CREATE TABLE IF NOT EXISTS tombstones (customer_id TEXT, key_hash TEXT, created_at TEXT);
