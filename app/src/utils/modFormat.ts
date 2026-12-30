const MOD_GROUP_ALIASES: Record<string, string> = {
  LocalPhysicalDamagePercent: "% Increased Phys",
  LocalIncreasedPhysicalDamagePercent: "% Increased Phys",
  LocalIncreasedPhysicalDamagePercentAndAccuracyRating: "Hybrid % Phys + Accuracy",
  LocalAddedPhysicalDamage: "Flat Phys Damage",
  PhysicalDamage: "Flat Phys Damage",
  IncreasedAttackSpeed: "Attack Speed",
  IncreasedCastSpeed: "Cast Speed",
  CastSpeed: "Cast Speed",
  IncreasedLife: "Maximum Life",
  LocalIncreasedEnergyShieldPercent: "% Energy Shield",
  DefencesPercent: "% Energy Shield / Defences",
  EnergyShieldPercent: "% Energy Shield",
  LocalBaseEnergyShield: "Flat Energy Shield",
  BaseLocalDefences: "Flat Energy Shield / Defences",
  BaseLocalDefencesAndDefencePercent: "Hybrid % ES / Defences",
  LocalIncreasedEnergyShieldPercentAndStunRecovery: "Hybrid % ES",
  LocalIncreasedEvasionRatingPercent: "% Evasion",
  LocalBaseEvasionRating: "Flat Evasion",
  LocalIncreasedArmourPercent: "% Armour",
  LocalBaseArmour: "Flat Armour",
  IncreaseSocketedGemLevel: "+Skills (Spell / Melee / Proj / Minion)",
  SpellSkillGemLevel: "+ Spell Skill Levels",
  AllSkillGemLevel: "+ All Skill Levels",
  ProjectileSkillGemLevel: "+ Projectile Skill Levels",
  MeleeSkillGemLevel: "+ Melee Skill Levels",
  MinionSkillGemLevel: "+ Minion Skill Levels",
  WeaponCasterDamagePrefix: "% Spell Damage",
  LightningDamage: "Added / Extra Lightning",
  ImpaleSurpassingChanceExtraction: "Bloodforged Impale Extract",
  BaseSpirit: "Spirit",
  CriticalStrikeChance: "Crit Chance",
  LocalCriticalStrikeChance: "Local Crit Chance",
  CriticalStrikeMultiplier: "Crit Damage Bonus",
  WeaponCriticalStrikeMultiplier: "Crit Damage Bonus",
  IgniteMagnitude: "Ignite Magnitude",
  AilmentMagnitude: "Ailment Magnitude",
  DamagingAilmentsDealDamageFaster: "Ailments Deal Damage Faster",
  FireResistance: "Fire Resistance",
  ColdResistance: "Cold Resistance",
  LightningResistance: "Lightning Resistance",
  ChaosResistance: "Chaos Resistance",
  AllResistances: "All Elemental Res",
  MovementVelocity: "Movement Speed",
  Spirit: "Spirit",
  MaximumMana: "Maximum Mana",
  IncreasedMana: "Maximum Mana",
  ManaRegeneration: "Mana Regeneration",
  Rarity: "Item Rarity",
  ItemFoundRarityIncrease: "Item Rarity",
  ItemFoundRarityIncreasePrefix: "Item Rarity (Prefix)",
  AdditionalArrows: "+ Additional Arrows",
  SpellDamage: "% Spell Damage",
  GlobalSpellDamage: "% Spell Damage",
  LightningDamagePercentage: "% Lightning Damage",
  FireDamagePercentage: "% Fire Damage",
  ColdDamagePercentage: "% Cold Damage",
};

export function formatModGroup(group: string): string {
  if (!group) return "";
  if (MOD_GROUP_ALIASES[group]) return MOD_GROUP_ALIASES[group];
  // Clean up common internal prefixes and split CamelCase / underscores
  const cleaned = group
    .replace(/^AbyssMod[A-Z][a-zA-Z]*/, (m) => m.replace(/^AbyssMod/, ""))
    .replace(/^Local/, "")
    .replace(/^Base/, "")
    .replace(/_/g, " ");
  const spaced = cleaned
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")
    .replace(/\s+/g, " ")
    .trim();
  return spaced || group;
}

/**
 * Token-aware mod search across internal group IDs, human-friendly aliases,
 * tags, tier names, and underlying RePoE stat IDs (e.g. "+skills", "spell skills",
 * "minion", "projectile", "es", "fire res").
 */
export function matchesModSearch(
  g: {
    group: string;
    side: string;
    tags?: string[];
    tiers?: Array<{ name?: string; stats?: Array<{ id?: string }> }>;
  },
  query: string
): boolean {
  const raw = query.trim().toLowerCase();
  if (!raw) return true;

  const haystackParts: string[] = [
    g.group.toLowerCase(),
    formatModGroup(g.group).toLowerCase(),
    g.side.toLowerCase(),
  ];
  if (g.tags) {
    for (const t of g.tags) haystackParts.push(t.toLowerCase());
  }
  if (g.tiers) {
    for (const t of g.tiers) {
      if (t.name) haystackParts.push(t.name.toLowerCase());
      if (t.stats) {
        for (const s of t.stats) {
          if (s.id) haystackParts.push(s.id.toLowerCase().replace(/_/g, " "));
        }
      }
    }
  }
  const haystack = haystackParts.join(" ");
  if (haystack.includes(raw)) return true;

  // Tokenize stripping leading +/-/% symbols and tolerate singular/plural ("skills" -> "skill")
  const tokens = raw
    .replace(/[+%/_-]+/g, " ")
    .split(/\s+/)
    .filter((tok) => tok.length > 0);
  if (tokens.length === 0) return true;

  return tokens.every((tok) => {
    if (haystack.includes(tok)) return true;
    if (tok.length > 3 && tok.endsWith("s") && haystack.includes(tok.slice(0, -1))) {
      return true;
    }
    return false;
  });
}
