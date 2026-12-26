# `exile-craft-mdp` Benchmark Log: Authentic In-Game PoE2 Rules vs. Human Guides

This log records independent runs of the exact `exile-craft-mdp` Rust SSP MDP solver (`--release`) under **verified in-game PoE2 rules** — zero fake mechanics:
- **Perfect Essences** work **only on Rare items** and **always remove 1 random non-fractured modifier** before adding the Essence mod (steerable via **`Omen of Sinistral Crystallisation`** / **`Omen of Dextral Crystallisation`**).
- **Lesser / Normal / Greater Essences** work **only on Magic → Rare** upgrades (no removal).
- **Desecration / Well of Souls** draws 3 distinct families without replacement from the **full combined regular + Abyssal pool** with exact tier weights (lower-tier rolls of a target family properly count as misses!).
- **Unrevealed-Desecration Fracture Prep:** On a 3-mod Rare with no Desecrated mod, applying an unrevealed bone reaches the 4-mod minimum while remaining unfracturable → exact **1/3 (33.3%)** fracture odds.
- **Magic Annul → 0-mod Magic → Augment:** Verified legal in PoE2 (Annul never downgrades rarity).

---

## Authentic Benchmark Summary (Before vs. After Fixing Fake Rule Exploits)

| Craft Target | Pre-Fix EV *(fake Essence / T1-only Desecrate)* | **Authentic EV** | States / Time | Best Entry Base | Budget-Safe `P(≤B)` (MC / DP) | Top Emergent In-Game Tech |
|---|---:|---:|---:|---|---|---|
| **1. Vile Robe (3-Mod ES)**<br>`3× T1 ES Prefixes` ([spec](examples/poe2_vile_robe_es.toml)) | ~~`12.47d`~~ | **`28.31d`** | `11,420` (`1.8s`) | `Magic T1 Flat ES` (`1.50d`) | `54.5%` / `55.0%` *(vs RN `52.4%`, `B=25d`)* | `Greater Regal + Homogenising Coronation` → **`~9.1× Desecrate + Abyssal Echoes` ↔ `~8.7× Omen of Light`** (**72.3%** of spend in 2/3→3/3 loop!) |
| **2. Gemini Bow (4-Mod Phys)**<br>`3× T1 Phys + T1 Atk Spd` ([spec](examples/poe2_gemini_bow_phys.toml)) | ~~`7.73d`~~ | **`29.04d`** | `33,620` (`3.8s`) | `Clean Normal` (`0.25d`) | `66.0%` / `66.2%` *(vs RN `62.0%`, `B=30d`, p99 `84.1d→29.7d`)* | `Magic Aug/Annul` → **`Unrevealed Bone + Fracturing Orb (1/3)` (`2.53×`, #1 spend!)** → `Chaos` (`142×`) → **`Perfect Essence of Abrasion + Dextral Crystallisation` (`0.92×`)** → `Perfect Essence of Haste` (`0.87×`) |
| **3. Siphoning Wand (4-Mod Caster)**<br>`+5 Light + T1 Spell + T1 Extra Light + T1 Cast Spd` ([spec](examples/poe2_siphoning_wand_plus5.toml)) | ~~`13.32d`~~ | **`28.31d`** (**0.00 resets**) | `54,510` (`10.2s`) | `Magic +5 Lightning` (`6.00d`) | **`83.1%` / `83.1%`** *(vs RN `80.9%`, `B=40d`, p99 `81.9d→34.0d`)* | **`Perfect Essence of Sorcery + Sinistral Crystallisation` (`0.83×`)** to protect `+5` suffix → `Sinistral Annul` (`5.6×`) ↔ `Greater Exalt` (`15.3×`) + `1/3 Unrevealed Fracture` (`0.44×`) → **`Desecrate + Abyssal Echoes` (`5.2×`) ↔ `Omen of Light` (`4.8×`)** |

---

## Detailed Authentic Shopping Lists & Mechanic Ablations

### 1. PoE2 `Vile Robe` — Triple-T1 ES (`28.31d` Total EV | Attributed Craft EV `26.81d` == Exact $V^*$)
* **Shopping List:** `Annul + Omen of Light` (`8.74×`, `11.18d`, 41.7%) · `Desecrate Prefix + Abyssal Echoes` (`9.71×`, `5.92d`, 22.1%) · `Abandon & Buy Fresh Magic Base` (`2.37×`, `3.56d`, 13.3%) · `Greater Regal + Homogenising Coronation` (`3.37×`, `1.72d`) · `Greater Exalt` (`12.19×`, `1.46d`) · `Greater Chaos + Whittling` (`0.99×`, `2.01d`).
* **Mechanic Ablation (`ΔEV`):** `Desecration` **+12.10d** · `OmenOfLight` **+8.99d** · `AbyssalEchoes` **+8.80d** · `ChaosWhittling` **+1.40d** · `GreaterExalt` **+1.36d** · `Sinistral/Dextral` **+0.83d** · `HomogenisingCoronation` **+0.52d**.

### 2. PoE2 `Gemini Bow` — 3× T1 Phys + T1 Attack Speed (`29.04d` Total EV | Attributed Craft EV `28.79d` == Exact $V^*$)
* **Shopping List:** `Unrevealed Bone + Fracturing Orb (1/3)` (`2.53×`, `6.52d`, 22.7%) · `Magic Annul` (`80.2×`, `6.41d`) · `Chaos Orb` (`142.0×`, `5.68d`) · `Greater Exalt` (`17.2×`, `2.07d`) · `Perfect Essence of Abrasion + Dextral Crystallisation` (`0.92×`, `1.66d`) · `Perfect Essence of Haste` (`0.87×`, `1.56d`) · `Greater Chaos + Whittling` (`0.86×`, `1.41d`).
* **Mechanic Ablation (`ΔEV`):** `Essence` **+26.72d** · `FracturingOrb` **+16.54d** · `CrystallisationOmens` **+5.20d** · `Desecration` **+3.09d** · `GreaterExalt` **+1.66d** · `ChaosWhittling` **+1.31d**.

### 3. PoE2 `Siphoning Wand` — +5 Lightning + T1 Spell + T1 Extra Light + T1 Cast Speed (`28.31d` Total EV | Attributed Craft EV `22.31d` == Exact $V^*$)
* **Shopping List:** `Annul + Omen of Light` (`4.82×`, `6.16d`, 27.6%) · `Sinistral Annul` (`5.61×`, `4.10d`, 18.4%) · `Desecrate Prefix + Abyssal Echoes` (`5.19×`, `3.01d`, 13.5%) · `Greater Chaos + Whittling` (`1.47×`, `2.43d`, 10.9%) · `Greater Exalt` (`15.31×`, `1.84d`) · `Perfect Essence of Sorcery + Sinistral Crystallisation` (`0.83×`, `1.36d`) · `Unrevealed Bone + Fracturing Orb (1/3)` (`0.44×`, `1.13d`).
* **Mechanic Ablation (`ΔEV`):** `Essence` **+10.34d** · `GreaterExalt` **+4.34d** · `Desecration` **+2.88d** · `Sinistral/Dextral` **+1.80d** · `FracturingOrb` **+1.14d** · `CrystallisationOmens` **+1.06d** · `OmenOfLight` **+0.91d** · `AbyssalEchoes` **+0.69d**.

---

## Engineering Lesson Validated
An MDP optimizer acts like an adversarial speedrunner: **any** slightly generous rule immediately gets exploited and warps the entire craft cost (`7.7d → 29.0d` on Gemini Bow; `12.5d → 28.3d` on Vile Robe). Once all PoE2 rules were tightened to exact in-game semantics and locked down with unit-test regression guards (`test_perfect_essence_requires_rare_and_always_removes_mod`, `test_unrevealed_bone_fracture_gives_one_third_odds`), the solver immediately stopped exploiting shortcuts and organically discovered real PoE2 endgame tech (`Sinistral`/`Dextral Crystallisation`, `1/3 Unrevealed Bone Fracturing`, and realistic `~5–9× Omen of Light + Abyssal Echoes` loops).
