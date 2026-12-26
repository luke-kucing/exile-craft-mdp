-- PoE2-CraftBench v2 Unified Relational Schema (SQLite & DuckDB compatible; 1:1 Parquet export for raw NVIDIA Kumo Engine)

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
    listing_id       TEXT    PRIMARY KEY,
    league           TEXT    NOT NULL,
    item_slot        TEXT    NOT NULL,
    base_item        TEXT    NOT NULL,
    base_rank        INTEGER NOT NULL DEFAULT 0, -- 1..10 within slot (0 = long-tail/other)
    item_class       TEXT,
    ilvl             INTEGER NOT NULL,
    rarity           TEXT    NOT NULL,           -- normal | magic | rare
    segment          TEXT    NOT NULL,           -- clean_base | magic_base | fractured_base | finished_rare
    trade_status     TEXT    NOT NULL,           -- securable (Instant Buyout) | available | any
    price_band       TEXT    NOT NULL,           -- floor | 0.2-2d | 2-15d | 15-150d
    seller_hash      TEXT,                       -- salted SHA-256 prefix (zero PII; deduplicates price-fixers)
    item_fingerprint TEXT,                       -- SHA-256 of (base_item|ilvl|sorted mods) to detect relists & flips!
    corrupted        INTEGER NOT NULL DEFAULT 0,
    has_fractured    INTEGER NOT NULL DEFAULT 0,
    has_desecrated   INTEGER NOT NULL DEFAULT 0,
    has_crafted      INTEGER NOT NULL DEFAULT 0,
    mod_count        INTEGER NOT NULL DEFAULT 0,
    price_amount     DOUBLE  NOT NULL,
    price_currency   TEXT    NOT NULL,
    price_div        DOUBLE  NOT NULL,
    reprice_count    INTEGER NOT NULL DEFAULT 0, -- increments on in-place price edits
    is_outlier       INTEGER NOT NULL DEFAULT 0, -- non-destructive outlier/stale-meme flag
    indexed_ts       BIGINT,                     -- exact listing creation time from GGG API
    first_seen_ts    BIGINT  NOT NULL,
    last_seen_ts     BIGINT  NOT NULL,
    last_verified_ts BIGINT  NOT NULL,           -- last direct /fetch confirmation
    delisted_ts      BIGINT,                     -- set ONLY when direct /fetch confirms listing is gone!
    exit_type        TEXT    NOT NULL DEFAULT 'active', -- active | relisted_same_seller | flipped_new_seller | fast_exit | mid_exit | stale_exit
    relist_target_id TEXT                        -- points to newer listing_id if same item_fingerprint reappeared
);

CREATE TABLE IF NOT EXISTS item_mods (
    listing_id      TEXT    NOT NULL,
    mod_idx         INTEGER NOT NULL,
    mod_kind        TEXT    NOT NULL, -- fractured | desecrated | crafted | explicit | implicit | rune
    raw_text        TEXT    NOT NULL,
    parsed_group    TEXT,             -- GGG Trade2 stat hash (e.g. stat.explicit.stat_1509134228)
    repoe_group     TEXT,             -- mapped RePoE primary_group (bridges Trade2 <-> exile-craft-mdp!)
    side            TEXT,
    tier            INTEGER,
    required_level  INTEGER,
    PRIMARY KEY (listing_id, mod_idx),
    FOREIGN KEY (listing_id) REFERENCES listings(listing_id)
);

CREATE TABLE IF NOT EXISTS stat_map (
    stat_hash    TEXT PRIMARY KEY, -- e.g. explicit.stat_1509134228 or stat.explicit.stat_1509134228
    stat_text    TEXT NOT NULL,
    repoe_group  TEXT,
    side         TEXT,
    match_method TEXT
);

CREATE TABLE IF NOT EXISTS listing_price_events (
    listing_id    TEXT   NOT NULL,
    ts_unix       BIGINT NOT NULL,
    old_price_div DOUBLE NOT NULL,
    new_price_div DOUBLE NOT NULL,
    delta_div     DOUBLE NOT NULL,
    PRIMARY KEY (listing_id, ts_unix),
    FOREIGN KEY (listing_id) REFERENCES listings(listing_id)
);

CREATE TABLE IF NOT EXISTS base_floor_snapshots (
    ts_unix        BIGINT  NOT NULL,
    league         TEXT    NOT NULL,
    item_slot      TEXT    NOT NULL,
    base_item      TEXT    NOT NULL,
    ilvl_min       INTEGER NOT NULL,
    segment        TEXT    NOT NULL, -- clean_base | magic_base | fractured_base
    trade_status   TEXT    NOT NULL,
    sample_count   INTEGER NOT NULL,
    unique_sellers INTEGER NOT NULL,
    min_div        DOUBLE  NOT NULL,
    p25_div        DOUBLE  NOT NULL, -- robust buy-in floor (immune to single fake/mispriced listing)
    median_div     DOUBLE  NOT NULL,
    PRIMARY KEY (ts_unix, league, base_item, ilvl_min, segment)
);

CREATE TABLE IF NOT EXISTS meta_events (
    event_id      TEXT   PRIMARY KEY,
    event_ts      BIGINT NOT NULL,
    source        TEXT   NOT NULL, -- youtube_rss | manual_watchlist
    creator       TEXT   NOT NULL,
    title         TEXT   NOT NULL,
    url           TEXT,
    matched_slots TEXT,            -- comma-separated slots
    matched_bases TEXT,            -- comma-separated base items
    notes         TEXT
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

CREATE INDEX IF NOT EXISTS idx_listings_slot_seg ON listings(item_slot, base_item, segment, ilvl);
CREATE INDEX IF NOT EXISTS idx_listings_verify ON listings(delisted_ts, last_verified_ts);
CREATE INDEX IF NOT EXISTS idx_listings_fp ON listings(item_fingerprint, seller_hash, first_seen_ts);
CREATE INDEX IF NOT EXISTS idx_listings_times ON listings(indexed_ts, first_seen_ts, delisted_ts);
CREATE INDEX IF NOT EXISTS idx_currency_ts ON currency_prices(ts_unix, item_key);
CREATE INDEX IF NOT EXISTS idx_floor_base ON base_floor_snapshots(base_item, segment, ts_unix);
CREATE INDEX IF NOT EXISTS idx_meta_ts ON meta_events(event_ts, creator);
CREATE INDEX IF NOT EXISTS idx_reprice_lid ON listing_price_events(listing_id, ts_unix);
