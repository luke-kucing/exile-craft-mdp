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
  IncreaseSocketedGemLevel: "+ Skill Gem Levels",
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
