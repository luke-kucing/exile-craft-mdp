-- PoE2-CraftBench Unified Relational Schema (SQLite & DuckDB compatible; exports 1:1 to Parquet for raw NVIDIA Kumo Engine)

CREATE TABLE IF NOT EXISTS currency_prices (
    ts_unix        BIGINT NOT NULL,
    league         TEXT   NOT NULL,
    item_key       TEXT   NOT NULL,
    display_name   TEXT   NOT NULL,
    source         TEXT   NOT NULL,
    price_div      DOUBLE NOT NULL,
    chaos_per_div  DOUBLE,
    exalt_per_div  DOUBLE,
    PRIMARY KEY (ts_unix, league, item_key, source)
);

CREATE TABLE IF NOT EXISTS listings (
    listing_id      TEXT    PRIMARY KEY,
    league          TEXT    NOT NULL,
    item_slot       TEXT    NOT NULL, -- body_armour | gloves | boots | helmet | bow | trap | wand | amulet | ring
    base_item       TEXT    NOT NULL,
    base_rank       INTEGER NOT NULL DEFAULT 1, -- 1..5 within item_slot
    item_class      TEXT,
    ilvl            INTEGER NOT NULL,
    rarity          TEXT    NOT NULL, -- normal | magic | rare
    segment         TEXT    NOT NULL, -- clean_base | magic_base | fractured_base | finished_rare
    corrupted       INTEGER NOT NULL DEFAULT 0,
    has_fractured   INTEGER NOT NULL DEFAULT 0,
    has_desecrated  INTEGER NOT NULL DEFAULT 0,
    has_crafted     INTEGER NOT NULL DEFAULT 0,
    mod_count       INTEGER NOT NULL DEFAULT 0,
    price_amount    DOUBLE  NOT NULL,
    price_currency  TEXT    NOT NULL,
    price_div       DOUBLE  NOT NULL,
    first_seen_ts   BIGINT  NOT NULL,
    last_seen_ts    BIGINT  NOT NULL,
    delisted_ts     BIGINT           -- NULL while active; set when listing vanishes in a later poll
);

CREATE TABLE IF NOT EXISTS item_mods (
    listing_id      TEXT    NOT NULL,
    mod_idx         INTEGER NOT NULL,
    mod_kind        TEXT    NOT NULL, -- explicit | fractured | desecrated | crafted | implicit | enchant
    raw_text        TEXT    NOT NULL,
    parsed_group    TEXT,
    side            TEXT,             -- prefix | suffix
    tier            INTEGER,
    required_level  INTEGER,
    PRIMARY KEY (listing_id, mod_idx),
    FOREIGN KEY (listing_id) REFERENCES listings(listing_id)
);

CREATE TABLE IF NOT EXISTS mdp_rollouts (
    episode_id           BIGINT  NOT NULL,
    step                 INTEGER NOT NULL,
    spec_id              TEXT    NOT NULL,
    base_item            TEXT    NOT NULL,
    ilvl                 INTEGER NOT NULL,
    rarity               TEXT    NOT NULL,
    open_p               INTEGER NOT NULL,
    open_s               INTEGER NOT NULL,
    mod_count            INTEGER NOT NULL,
    action_taken         TEXT    NOT NULL,
    action_cost          DOUBLE  NOT NULL,
    mdp_v_abs            DOUBLE  NOT NULL,
    realized_rem_cost    DOUBLE  NOT NULL,
    residual_dv          DOUBLE  NOT NULL,
    reached_goal         INTEGER NOT NULL,
    abstract_state_label TEXT    NOT NULL,
    PRIMARY KEY (episode_id, step)
);

CREATE TABLE IF NOT EXISTS rollout_mods (
    episode_id     BIGINT  NOT NULL,
    step           INTEGER NOT NULL,
    mod_idx        INTEGER NOT NULL,
    mod_id         TEXT    NOT NULL,
    primary_group  TEXT    NOT NULL,
    side           TEXT    NOT NULL,
    tier           INTEGER NOT NULL,
    required_level INTEGER NOT NULL,
    fractured      INTEGER NOT NULL,
    desecrated     INTEGER NOT NULL,
    crafted        INTEGER NOT NULL,
    PRIMARY KEY (episode_id, step, mod_idx)
);

CREATE INDEX IF NOT EXISTS idx_listings_base_seg ON listings(item_slot, base_item, segment, ilvl);
CREATE INDEX IF NOT EXISTS idx_listings_times ON listings(first_seen_ts, delisted_ts);
CREATE INDEX IF NOT EXISTS idx_currency_ts ON currency_prices(ts_unix, item_key);
