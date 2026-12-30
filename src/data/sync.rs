use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use serde::Serialize;
use serde_json::Value;

use crate::data::repoe::{ExchangeRates, PriceTable};
use crate::data::spec::GameMode;

const USER_AGENT: &str = "exile-craft-mdp/0.1 (https://github.com/local/exile-craft-mdp)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceSource {
    Auto,
    PoeNinja,
    Poe2Scout,
}

#[derive(Debug, Clone)]
pub struct SyncOptions {
    pub game: GameMode,
    pub league: String,
    pub out_dir: std::path::PathBuf,
    pub skip_repoe: bool,
    pub skip_prices: bool,
    pub price_source: PriceSource,
    pub weights_url: Option<String>,
    pub force: bool,
}

/// Create a `curl` command that never flashes a visible console window on Windows GUI apps.
pub fn new_hidden_curl() -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new("curl");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

/// Download a URL to a string via native system `curl` (keeps binary tiny with zero TLS crate bloat).
fn fetch_text(url: &str) -> Result<String> {
    let output = new_hidden_curl()
        .args([
            "-fsSL",
            "--compressed",
            "--max-time",
            "60",
            "-H",
            &format!("User-Agent: {USER_AGENT}"),
            "-H",
            "Accept: application/json",
            url,
        ])
        .output()
        .with_context(|| format!("failed to invoke curl for {url}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!(
            "HTTP fetch failed for {url} (status {}): {}",
            output.status,
            stderr.trim()
        ));
    }

    String::from_utf8(output.stdout)
        .with_context(|| format!("response from {url} was not valid UTF-8"))
}

/// Download a URL directly to disk if missing or older than `max_age` (unless `force`).
fn download_to_file(url: &str, dest: &Path, max_age: Duration, force: bool) -> Result<bool> {
    if !force
        && dest.exists()
        && let Ok(meta) = fs::metadata(dest)
        && let Ok(modified) = meta.modified()
        && let Ok(elapsed) = SystemTime::now().duration_since(modified)
        && elapsed < max_age
    {
        return Ok(false);
    }

    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    let tmp = dest.with_extension("tmp");
    let status = new_hidden_curl()
        .args([
            "-fsSL",
            "--compressed",
            "--max-time",
            "120",
            "-H",
            &format!("User-Agent: {USER_AGENT}"),
            "-o",
            tmp.to_str().ok_or_else(|| anyhow!("non-UTF8 path"))?,
            url,
        ])
        .status()
        .with_context(|| format!("failed to invoke curl for {url}"))?;

    if !status.success() {
        let _ = fs::remove_file(&tmp);
        return Err(anyhow!("download failed for {url} (exit {status})"));
    }

    fs::rename(&tmp, dest)?;
    Ok(true)
}

/// Summary returned by `run_sync_report` (machine-readable for `--json` & UI wrappers).
#[derive(Debug, Clone, Serialize)]
pub struct SyncReport {
    pub game: GameMode,
    pub league: String,
    pub out_dir: String,
    pub prices_synced: usize,
    pub exchange_rates: Option<ExchangeRates>,
}

/// Load a cached live `PriceTable` if <1h old, otherwise fetch fresh prices from poe.ninja / poe2scout
/// and persist to `cache_path`.
pub fn load_or_fetch_live_prices(
    game: GameMode,
    league: &str,
    source: PriceSource,
    cache_path: &Path,
    force: bool,
) -> Result<PriceTable> {
    let price_ttl = Duration::from_secs(3600);
    let is_fresh = !force
        && cache_path.exists()
        && fs::metadata(cache_path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| SystemTime::now().duration_since(t).ok())
            .is_some_and(|e| e < price_ttl);

    if is_fresh {
        return PriceTable::load(cache_path);
    }

    let table = fetch_live_prices(game, league, source)?;
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(&table)?;
    fs::write(cache_path, json)?;
    Ok(table)
}

/// Synchronize RePoE JSON files and live market prices into `opts.out_dir`.
pub fn run_sync(opts: &SyncOptions) -> Result<()> {
    let _ = run_sync_report(opts, false)?;
    Ok(())
}

/// Synchronize RePoE + live prices and return a structured `SyncReport`.
pub fn run_sync_report(opts: &SyncOptions, quiet: bool) -> Result<SyncReport> {
    fs::create_dir_all(&opts.out_dir)?;

    // 1. RePoE JSON files (`base_items.json`, `mods.json`, optional `essences.json`)
    if !opts.skip_repoe {
        let repoe_dir = opts.out_dir.join("repoe");
        fs::create_dir_all(&repoe_dir)?;

        let (base_url, files): (&str, Vec<(&str, &str, bool)>) = match opts.game {
            GameMode::Poe2 => (
                "https://repoe-fork.github.io/poe2",
                vec![
                    ("base_items.min.json", "base_items.json", true),
                    ("mods.min.json", "mods.json", true),
                    ("essences.min.json", "essences.json", false),
                ],
            ),
            GameMode::Poe1 => (
                "https://repoe-fork.github.io",
                vec![
                    ("base_items.min.json", "base_items.json", true),
                    ("mods.min.json", "mods.json", true),
                    ("essences.min.json", "essences.json", false),
                ],
            ),
        };

        let repoe_ttl = Duration::from_secs(24 * 3600);
        for (remote, local, required) in files {
            let url = format!("{base_url}/{remote}");
            let dest = repoe_dir.join(local);
            match download_to_file(&url, &dest, repoe_ttl, opts.force) {
                Ok(true) if !quiet => println!("  [downloaded] {url} -> {}", dest.display()),
                Ok(false) if !quiet => println!("  [cached]     {} (< 24h old)", dest.display()),
                Ok(_) => {}
                Err(e) if !required => {
                    if !quiet {
                        println!("  [optional]   skipped {remote} ({e})");
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    // 2. Optional PoE2 community weight overlay JSON
    if let Some(url) = &opts.weights_url {
        let dest = opts.out_dir.join("poe2_weights.json");
        let downloaded = download_to_file(url, &dest, Duration::from_secs(24 * 3600), opts.force)?;
        if !quiet {
            println!(
                "  [{}] weight overlay -> {}",
                if downloaded { "downloaded" } else { "cached" },
                dest.display()
            );
        }
    }

    // 3. Live Currency / Omen / Essence / Forgemark / Bloodvial Prices -> `prices.json`
    let mut prices_synced = 0usize;
    let mut exchange_rates = None;
    if !opts.skip_prices {
        let prices_path = opts.out_dir.join("prices.json");
        let price_ttl = Duration::from_secs(3600);
        let is_fresh = !opts.force
            && prices_path.exists()
            && fs::metadata(&prices_path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| SystemTime::now().duration_since(t).ok())
                .is_some_and(|e| e < price_ttl);

        let table = if is_fresh {
            if !quiet {
                println!("  [cached]     {} (< 1h old)", prices_path.display());
            }
            PriceTable::load(&prices_path)?
        } else {
            let table = fetch_live_prices(opts.game, &opts.league, opts.price_source)?;
            let json = serde_json::to_string_pretty(&table)?;
            fs::write(&prices_path, json)?;
            if !quiet {
                println!(
                    "  [synced]     {} normalized prices -> {}",
                    table.prices.len(),
                    prices_path.display()
                );
            }
            table
        };

        prices_synced = table.prices.len();
        exchange_rates = table.exchange_rates.clone();
        if !quiet {
            let (c_per_d, ex_per_d) = table.inferred_rates();
            if c_per_d.is_some() || ex_per_d.is_some() {
                println!(
                    "  [rates]      1 div = {}c | {}ex",
                    c_per_d.map(|v| format!("{v:.1}")).unwrap_or_else(|| "?".into()),
                    ex_per_d.map(|v| format!("{v:.1}")).unwrap_or_else(|| "?".into())
                );
            }
        }
    }

    Ok(SyncReport {
        game: opts.game,
        league: opts.league.clone(),
        out_dir: opts.out_dir.display().to_string(),
        prices_synced,
        exchange_rates,
    })
}

/// Fetch and normalize live prices into a Divine-denominated `PriceTable`.
pub fn fetch_live_prices(
    game: GameMode,
    league: &str,
    source: PriceSource,
) -> Result<PriceTable> {
    let encoded_league = url_encode(league);

    match game {
        GameMode::Poe1 => fetch_poe1_ninja_prices(&encoded_league, league),
        GameMode::Poe2 => match source {
            PriceSource::Poe2Scout => fetch_poe2_scout_prices(&encoded_league, league),
            PriceSource::PoeNinja => fetch_poe2_ninja_prices(&encoded_league, league),
            PriceSource::Auto => fetch_poe2_ninja_prices(&encoded_league, league)
                .or_else(|_| fetch_poe2_scout_prices(&encoded_league, league)),
        },
    }
}

fn fetch_poe1_ninja_prices(encoded_league: &str, league_name: &str) -> Result<PriceTable> {
    let curr_url = format!(
        "https://poe.ninja/api/data/currencyoverview?league={encoded_league}&type=Currency"
    );
    let ess_url = format!(
        "https://poe.ninja/api/data/itemoverview?league={encoded_league}&type=Essence"
    );
    let omen_url = format!(
        "https://poe.ninja/api/data/itemoverview?league={encoded_league}&type=Omen"
    );

    let curr_body = fetch_text(&curr_url)?;
    let mut raw_chaos = parse_poe1_ninja_currency(&curr_body)?;

    if let Ok(ess_body) = fetch_text(&ess_url)
        && let Ok(map) = parse_poe1_ninja_items(&ess_body)
    {
        raw_chaos.extend(map);
    }
    if let Ok(omen_body) = fetch_text(&omen_url)
        && let Ok(map) = parse_poe1_ninja_items(&omen_body)
    {
        raw_chaos.extend(map);
    }

    let mut table = normalize_prices_to_divines(&raw_chaos, GameMode::Poe1);
    if let Some(rates) = &mut table.exchange_rates {
        rates.source = Some("poe.ninja".to_string());
        rates.league = Some(league_name.to_string());
    }
    Ok(table)
}

fn fetch_poe2_ninja_prices(encoded_league: &str, league_name: &str) -> Result<PriceTable> {
    // Query all PoE2 1.0.0 Currency Exchange categories (missing/unused ones skip cleanly).
    let categories = [
        "Currency",
        "Essences",
        "Ritual",
        "Abyss",
        "ForgemarksAndBloodmarks",
        "Forgemarks",
        "Bloodmarks",
        "Alloys",
        "Expedition",
        "Delirium",
        "Breach",
        "Runes",
        "SoulCores",
        "Fragments",
    ];
    let mut raw_primary: HashMap<String, f64> = HashMap::new();
    let mut any_ok = false;

    for cat in categories {
        let url = format!(
            "https://poe.ninja/poe2/api/economy/exchange/current/overview?league={encoded_league}&type={cat}"
        );
        if let Ok(body) = fetch_text(&url)
            && let Ok(map) = parse_poe2_ninja_exchange(&body)
            && !map.is_empty()
        {
            raw_primary.extend(map);
            any_ok = true;
        }
    }

    if !any_ok {
        return Err(anyhow!(
            "poe.ninja PoE2 exchange returned no items for league '{league_name}'"
        ));
    }

    let mut table = normalize_prices_to_divines(&raw_primary, GameMode::Poe2);
    if let Some(rates) = &mut table.exchange_rates {
        rates.source = Some("poe.ninja".to_string());
        rates.league = Some(league_name.to_string());
    }
    Ok(table)
}

fn fetch_poe2_scout_prices(encoded_league: &str, league_name: &str) -> Result<PriceTable> {
    let categories = ["currency", "essences", "ritual", "abyss", "expedition", "runes"];
    let mut raw: HashMap<String, f64> = HashMap::new();
    let mut any_ok = false;

    for cat in categories {
        let url = format!(
            "https://api.poe2scout.com/items/currency/{cat}?league={encoded_league}"
        );
        if let Ok(body) = fetch_text(&url)
            && let Ok(map) = parse_poe2_scout_payload(&body)
            && !map.is_empty()
        {
            raw.extend(map);
            any_ok = true;
        }
    }

    if !any_ok {
        return Err(anyhow!(
            "poe2scout API returned no items for league '{league_name}'"
        ));
    }

    let mut table = normalize_prices_to_divines(&raw, GameMode::Poe2);
    if let Some(rates) = &mut table.exchange_rates {
        rates.source = Some("poe2scout".to_string());
        rates.league = Some(league_name.to_string());
    }
    Ok(table)
}

/// Parse PoE1 `poe.ninja` `currencyoverview` JSON into `(display_name -> chaos_value)`.
pub fn parse_poe1_ninja_currency(json_str: &str) -> Result<HashMap<String, f64>> {
    let v: Value = serde_json::from_str(json_str)?;
    let mut out = HashMap::new();
    out.insert("Chaos Orb".to_string(), 1.0);
    if let Some(lines) = v.get("lines").and_then(|x| x.as_array()) {
        for line in lines {
            if let (Some(name), Some(val)) = (
                line.get("currencyTypeName").and_then(|x| x.as_str()),
                line.get("chaosEquivalent").and_then(|x| x.as_f64()),
            ) && val > 0.0
            {
                out.insert(name.to_string(), val);
            }
        }
    }
    Ok(out)
}

/// Parse PoE1 `poe.ninja` `itemoverview` JSON into `(display_name -> chaos_value)`.
pub fn parse_poe1_ninja_items(json_str: &str) -> Result<HashMap<String, f64>> {
    let v: Value = serde_json::from_str(json_str)?;
    let mut out = HashMap::new();
    if let Some(lines) = v.get("lines").and_then(|x| x.as_array()) {
        for line in lines {
            if let (Some(name), Some(val)) = (
                line.get("name").and_then(|x| x.as_str()),
                line.get("chaosValue").and_then(|x| x.as_f64()),
            ) && val > 0.0
            {
                out.insert(name.to_string(), val);
            }
        }
    }
    Ok(out)
}

/// Parse PoE2 `poe.ninja` exchange overview JSON into `(display_name -> primaryValue)`.
///
/// Supports both `{ items: [{ id, name }], lines: [{ id, primaryValue }] }`
/// and flat `{ lines: [{ name, primaryValue | divineValue | exaltedValue }] }`.
pub fn parse_poe2_ninja_exchange(json_str: &str) -> Result<HashMap<String, f64>> {
    let v: Value = serde_json::from_str(json_str)?;
    let mut id_to_name: HashMap<String, String> = HashMap::new();
    if let Some(items) = v.get("items").and_then(|x| x.as_array()) {
        for item in items {
            if let (Some(id), Some(name)) = (
                item.get("id").and_then(|x| x.as_str()),
                item.get("name").and_then(|x| x.as_str()),
            ) {
                id_to_name.insert(id.to_string(), name.to_string());
            }
        }
    }

    let mut out = HashMap::new();
    if let Some(lines) = v.get("lines").and_then(|x| x.as_array()) {
        for line in lines {
            let name = line
                .get("name")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string())
                .or_else(|| {
                    line.get("id")
                        .and_then(|x| x.as_str())
                        .and_then(|id| id_to_name.get(id).cloned())
                });
            let val = line
                .get("primaryValue")
                .or_else(|| line.get("divineValue"))
                .or_else(|| line.get("exaltedValue"))
                .or_else(|| line.get("chaosValue"))
                .and_then(|x| x.as_f64());

            if let (Some(n), Some(p)) = (name, val)
                && p > 0.0
            {
                out.insert(n, p);
            }
        }
    }
    Ok(out)
}

/// Parse `api.poe2scout.com` JSON array or `{ items: [...] }` into `(display_name -> raw_value)`.
pub fn parse_poe2_scout_payload(json_str: &str) -> Result<HashMap<String, f64>> {
    let v: Value = serde_json::from_str(json_str)?;
    let arr = v
        .as_array()
        .or_else(|| v.get("items").and_then(|x| x.as_array()))
        .ok_or_else(|| anyhow!("unexpected poe2scout JSON shape (expected array or {{items: []}})"))?;

    let mut out = HashMap::new();
    for item in arr {
        let name = item
            .get("text")
            .or_else(|| item.get("name"))
            .and_then(|x| x.as_str());
        let val = item
            .get("currentPrice")
            .or_else(|| item.get("exaltedValue"))
            .or_else(|| item.get("chaosValue"))
            .and_then(|x| x.as_f64());

        if let (Some(n), Some(p)) = (name, val)
            && p > 0.0
        {
            out.insert(n.to_string(), p);
        }
    }
    Ok(out)
}

/// Convert raw market prices (in Chaos, Exalts, or Divines) into our canonical Divine-denominated `PriceTable`.
pub fn normalize_prices_to_divines(raw: &HashMap<String, f64>, game: GameMode) -> PriceTable {
    // Determine Divine Orb divisor (if Divine Orb is present and > 1.0, raw values are in Chaos/Exalts).
    let div_rate = raw
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("Divine Orb"))
        .map(|(_, &v)| v)
        .filter(|&v| v > 0.0)
        .unwrap_or(1.0);

    let mut prices = BTreeMap::new();

    // Canonical display-name -> internal solver key mapping (PoE1 + PoE2 1.0.0 complete!)
    let canonical_map: &[(&str, &str)] = &[
        ("Divine Orb", "divine_orb"),
        ("Orb of Transmutation", "orb_of_transmutation"),
        ("Greater Orb of Transmutation", "greater_transmutation_orb"),
        ("Perfect Orb of Transmutation", "perfect_transmutation_orb"),
        ("Orb of Augmentation", "orb_of_augmentation"),
        ("Greater Orb of Augmentation", "greater_augmentation_orb"),
        ("Perfect Orb of Augmentation", "perfect_augmentation_orb"),
        ("Regal Orb", "regal_orb"),
        ("Greater Regal Orb", "greater_regal_orb"),
        ("Perfect Regal Orb", "perfect_regal_orb"),
        ("Orb of Alchemy", "orb_of_alchemy"),
        ("Exalted Orb", "exalted_orb"),
        ("Greater Exalted Orb", "greater_exalted_orb"),
        ("Perfect Exalted Orb", "perfect_exalted_orb"),
        ("Orb of Annulment", "orb_of_annulment"),
        ("Chaos Orb", "chaos_orb"),
        ("Greater Chaos Orb", "greater_chaos_orb"),
        ("Perfect Chaos Orb", "perfect_chaos_orb"),
        ("Fracturing Orb", "fracturing_orb"),
        ("Orb of Scouring", "orb_of_scouring"),
        ("Veiled Orb", "veiled_orb"),
        // Ritual Omens
        ("Omen of Sinistral Exaltation", "omen_sinistral_exaltation"),
        ("Omen of Dextral Exaltation", "omen_dextral_exaltation"),
        ("Omen of Greater Exaltation", "omen_greater_exaltation"),
        ("Omen of Catalysing Exaltation", "omen_catalysing_exaltation"),
        ("Omen of Sinistral Coronation", "omen_sinistral_coronation"),
        ("Omen of Dextral Coronation", "omen_dextral_coronation"),
        ("Omen of Sinistral Alchemy", "omen_sinistral_alchemy"),
        ("Omen of Dextral Alchemy", "omen_dextral_alchemy"),
        ("Omen of Sinistral Annulment", "omen_sinistral_annulment"),
        ("Omen of Dextral Annulment", "omen_dextral_annulment"),
        ("Omen of Sinistral Erasure", "omen_sinistral_erasure"),
        ("Omen of Dextral Erasure", "omen_dextral_erasure"),
        ("Omen of Sinistral Crystallisation", "omen_sinistral_crystallisation"),
        ("Omen of Dextral Crystallisation", "omen_dextral_crystallisation"),
        ("Omen of Whittling", "omen_of_whittling"),
        ("Omen of Homogenising Exaltation", "omen_homogenising_exaltation"),
        ("Omen of Homogenising Coronation", "omen_homogenising_coronation"),
        ("Omen of Sinistral Necromancy", "omen_sinistral_necromancy"),
        ("Omen of Dextral Necromancy", "omen_dextral_necromancy"),
        ("Omen of Abyssal Echoes", "omen_of_abyssal_echoes"),
        ("Omen of Light", "omen_of_light"),
        ("Omen of the Liege", "omen_of_the_liege"),
        ("Omen of the Blackblooded", "omen_of_the_blackblooded"),
        ("Omen of the Sovereign", "omen_of_the_sovereign"),
        ("Omen of Sanctification", "omen_of_sanctification"),
        ("Omen of Corruption", "omen_of_corruption"),
        ("Omen of Putrefaction", "omen_of_putrefaction"),
        ("Omen of Recombination", "omen_of_recombination"),
        ("Essence of the Abyss", "essence_of_the_abyss"),
        ("Essence of the Breach", "essence_of_the_breach"),
        ("Raw Bloodstone", "raw_bloodstone"),
        ("Altered Collarbone", "altered_collarbone"),
        // PoE2 Catalysts (Rings / Amulets)
        ("Flesh Catalyst", "catalyst_flesh"),
        ("Carapace Catalyst", "catalyst_carapace"),
        ("Sibilant Catalyst", "catalyst_sibilant"),
        ("Reaver Catalyst", "catalyst_reaver"),
        ("Skittering Catalyst", "catalyst_skittering"),
        ("Adaptive Catalyst", "catalyst_adaptive"),
        ("Neural Catalyst", "catalyst_neural"),
        ("Necrotic Catalyst", "catalyst_necrotic"),
        ("Xoph's Catalyst", "catalyst_xoph"),
        ("Tul's Catalyst", "catalyst_tul"),
        ("Esh's Catalyst", "catalyst_esh"),
        ("Chayula's Catalyst", "catalyst_chayula"),
        ("Uul-Netol's Catalyst", "catalyst_uul_netol"),
        // PoE2 1.0.0 Bloodvials
        ("Bloodvial of Komaki", "bloodvial_weapon"),
        ("Bloodvial of Eldra", "bloodvial_armour"),
        ("Bloodvial of Rithva", "bloodvial_jewellery"),
        ("Bloodvial of Sevira", "bloodvial_sevira"),
        // PoE2 1.0.0 Forgemarks (Weapon / Armour / Jewellery)
        ("Crimson Iron", "crimson_iron"),
        ("Sanguine Iron", "sanguine_iron"),
        ("Sovereign Iron", "sovereign_iron"),
        ("Scarlet Hide", "scarlet_hide"),
        ("Incurable Hide", "incurable_hide"),
        ("Undying Hide", "undying_hide"),
        ("Vermilion Gold", "vermilion_gold"),
        ("Refined Gold", "refined_gold"),
        ("Eternal Gold", "eternal_gold"),
        // PoE2 1.0.0c Upgrading Forgemarks (renamed from Crimson Copper / Leather / Silver)
        ("Sanguar Resin", "sanguar_resin"),
        ("Crimson Copper", "sanguar_resin"),
        ("Sanguar Thread", "sanguar_thread"),
        ("Crimson Leather", "sanguar_thread"),
        ("Sanguar Oil", "sanguar_oil"),
        ("Crimson Silver", "sanguar_oil"),
        // PoE2 1.0.0 Resistance Fluxes
        ("Blazing Flux", "blazing_flux"),
        ("Chilling Flux", "chilling_flux"),
        ("Crackling Flux", "crackling_flux"),
        ("Void Flux", "void_flux"),
        // PoE2 Abyssal Desecration Bones (Preserved + Ancient floor-40!)
        ("Preserved Rib", "preserved_rib"),
        ("Preserved Jawbone", "preserved_jawbone"),
        ("Preserved Collarbone", "preserved_collarbone"),
        ("Ancient Rib", "ancient_rib"),
        ("Ancient Jawbone", "ancient_jawbone"),
        ("Ancient Collarbone", "ancient_collarbone"),
        // Decay / Expedition Runes
        ("Katla's Gloom", "katlas_gloom"),
    ];

    for (display_name, &val) in raw {
        let div_val = val / div_rate;
        if let Some((_, key)) = canonical_map
            .iter()
            .find(|(d, _)| d.eq_ignore_ascii_case(display_name))
        {
            prices.insert((*key).to_string(), div_val);
        }
        // Keep Essences, Alloys, and Catalysts verbatim.
        let lower = display_name.to_ascii_lowercase();
        if lower.contains("essence") || lower.contains("alloy") || lower.contains("catalyst") {
            prices.insert(display_name.clone(), div_val);
        }
    }

    // Populate generic fallback keys from slot-specific Forgemarks / Ancient Bones if present.
    if let Some(&v) = prices
        .get("crimson_iron")
        .or_else(|| prices.get("scarlet_hide"))
        .or_else(|| prices.get("vermilion_gold"))
    {
        prices.entry("forgemark".to_string()).or_insert(v);
    }
    if let Some(&v) = prices
        .get("sanguine_iron")
        .or_else(|| prices.get("incurable_hide"))
        .or_else(|| prices.get("refined_gold"))
    {
        prices.entry("greater_forgemark".to_string()).or_insert(v);
    }
    if let Some(&v) = prices
        .get("sovereign_iron")
        .or_else(|| prices.get("undying_hide"))
        .or_else(|| prices.get("eternal_gold"))
    {
        prices.entry("perfect_forgemark".to_string()).or_insert(v);
    }
    if let Some(&v) = prices
        .get("preserved_rib")
        .or_else(|| prices.get("preserved_jawbone"))
        .or_else(|| prices.get("preserved_collarbone"))
    {
        prices.entry("abyssal_bone".to_string()).or_insert(v);
    }
    if let Some(&v) = prices
        .get("ancient_rib")
        .or_else(|| prices.get("ancient_jawbone"))
        .or_else(|| prices.get("ancient_collarbone"))
    {
        prices.entry("ancient_bone".to_string()).or_insert(v);
    }

    if game == GameMode::Poe1 {
        prices.entry("metamod_lock".to_string()).or_insert(2.0);
    } else {
        prices.entry("recombinator_fee".to_string()).or_insert(0.05);
    }

    // Compute live ex/c/div exchange rates for multi-currency display!
    let ex_per_div = prices
        .get("exalted_orb")
        .copied()
        .filter(|&v| v > 0.0)
        .map(|v| 1.0 / v);
    let chaos_per_div = prices
        .get("chaos_orb")
        .copied()
        .filter(|&v| v > 0.0)
        .map(|v| 1.0 / v);
    let exalt_per_chaos = match (ex_per_div, chaos_per_div) {
        (Some(ex), Some(c)) if c > 0.0 => Some(ex / c),
        _ => None,
    };
    let synced_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs());

    let exchange_rates = if ex_per_div.is_some() || chaos_per_div.is_some() {
        Some(ExchangeRates {
            source: None,
            league: None,
            synced_at_unix,
            exalt_per_div: ex_per_div,
            chaos_per_div,
            exalt_per_chaos,
        })
    } else {
        None
    };

    PriceTable {
        unit: "div".to_string(),
        exchange_rates,
        prices,
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}
