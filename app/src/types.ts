export type GameMode = "poe1" | "poe2";
export type AffixSide = "prefix" | "suffix";
export type ItemRarity = "normal" | "magic" | "rare";
export type SolverMode = "auto" | "late_refinement" | "lao_star" | "bfs";
export type ComputeMode = "server" | "wasm";

export interface ExchangeRates {
  source?: string;
  league?: string;
  synced_at_unix?: number;
  exalt_per_div?: number;
  chaos_per_div?: number;
  exalt_per_chaos?: number;
}

export interface PriceSnapshot {
  unit: string;
  source_label: string;
  exchange_rates?: ExchangeRates;
  chaos_per_div?: number;
  exalt_per_div?: number;
  prices: Record<string, number>;
  fallback_keys: string[];
}

export interface InitialModSpec {
  group: string;
  side?: AffixSide;
  tier_max: number;
  fractured?: boolean;
  desecrated?: boolean;
  crafted?: boolean;
}

export interface BuyInBase {
  name: string;
  cost: number;
  rarity?: ItemRarity;
  initial_mods: InitialModSpec[];
}

export interface TargetClause {
  group: string;
  side?: AffixSide;
  tier_max: number;
  min_required_level?: number;
}

export interface AtLeastGroup {
  k: number;
  of: TargetClause[];
}

export interface GoalSpec {
  all_of: TargetClause[];
  at_least_groups?: AtLeastGroup[];
  min_open_prefixes?: number;
  min_open_suffixes?: number;
}

export interface SalvageRule {
  name: string;
  min_target_hits: number;
  value: number;
}

export interface RiskSpec {
  budget?: number;
  budget_buckets?: number;
  risk_aversion_lambda?: number;
  monte_carlo_rollouts?: number;
  weight_sensitivity_pct?: number;
  weight_sensitivity_trials?: number;
  max_states?: number;
  tablet_3_to_1_recycle?: boolean;
}

export interface CraftSpec {
  game: GameMode;
  base_item: string;
  ilvl: number;
  buy_in_bases: BuyInBase[];
  recombinator_donors?: unknown[];
  goal: GoalSpec;
  enabled_methods: string[];
  essences: string[];
  salvage_rules?: SalvageRule[];
  risk?: RiskSpec;
}

export interface PresetSummary {
  id: string;
  filename: string;
  title: string;
  game: GameMode;
  base_item: string;
  ilvl: number;
  repoe_dir: string;
  suggested_sell_price: number;
  spec: CraftSpec;
}

export interface BaseItemCatalogEntry {
  name: string;
  item_class: string;
  tags: string[];
  repoe_dir: string;
  essences: string[];
  req_level?: number;
  base_stats_summary?: string;
  implicits?: string[];
  base_power_score?: number;
}

export interface ModStat {
  id: string;
  min: number;
  max: number;
}

export interface ModTierInfo {
  id: string;
  name: string;
  tier: number;
  required_level: number;
  weight: number;
  stats: ModStat[];
}

export interface ModGroupInfo {
  group: string;
  side: AffixSide;
  is_desecrated: boolean;
  is_bloodforged: boolean;
  is_essence_only: boolean;
  tags: string[];
  total_weight: number;
  tiers: ModTierInfo[];
}

export interface BaseModsResponse {
  base_item: string;
  item_class: string;
  ilvl: number;
  tags: string[];
  essences: string[];
  groups: ModGroupInfo[];
}

export interface PolicyProfile {
  expected_cost_exact: number;
  mean: number;
  p50: number;
  p90: number;
  p99: number;
  std_dev: number;
  avg_steps: number;
  avg_resets: number;
  prob_within_budget?: number;
}

export interface BuyInEntrySummary {
  name: string;
  buy_cost: number;
  craft_ev: number;
  total_ev: number;
  total_ev_formatted: string;
  states: number;
  edges: number;
  state_capped?: boolean;
  solver_engine?: string;
  expanded_states?: number;
  envelope_states?: number | null;
  first_action: string;
}

export interface StateModTag {
  group: string;
  side: AffixSide;
  tier_max: number;
  fractured?: boolean;
  desecrated?: boolean;
  crafted?: boolean;
  blocked?: boolean;
}

export interface PlaybookRow {
  milestone_hits: number;
  state_label: string;
  is_start?: boolean;
  rarity?: string;
  filled_p?: number;
  max_p?: number;
  filled_s?: number;
  max_s?: number;
  mod_tags?: StateModTag[];
  status_flags?: string[];
  remaining_ev: number;
  remaining_ev_formatted: string;
  action_name: string;
  action_cost: number;
  note: string;
}

export interface ActionUsage {
  action_name: string;
  expected_uses: number;
  expected_spend: number;
  share_of_cost_pct: number;
}

export interface MilestoneSpendRow {
  hits: number;
  total_targets: number;
  expected_visits: number;
  expected_spend: number;
  share_pct: number;
}

export interface SideCompletionAnalysis {
  finish_prefixes_ev: number;
  finish_suffixes_ev: number;
  harder_side: string;
  difficulty_ratio: number;
  recommended_buy_side: string;
  summary: string;
}

export interface FlipOpportunityRow {
  state_label: string;
  hits: number;
  total_targets?: number;
  category_badge?: string;
  filled_p?: number;
  max_p?: number;
  filled_s?: number;
  max_s?: number;
  mod_tags?: StateModTag[];
  status_flags?: string[];
  has_fractured_target: boolean;
  remaining_craft_ev: number;
  remaining_craft_ev_formatted: string;
  max_buy_price_at_breakeven: number;
  best_first_action: string;
}

export interface SolveResponse {
  game: GameMode;
  base_item: string;
  item_class: string;
  ilvl: number;
  goal: string;
  unit: string;
  exchange_rates?: ExchangeRates;
  solve_ms: number;
  warnings: string[];
  entries: BuyInEntrySummary[];
  optimal_entry: string;
  optimal_buy_cost: number;
  optimal_craft_ev: number;
  optimal_total_ev: number;
  optimal_total_ev_formatted: string;
  risk_neutral: PolicyProfile;
  risk_averse: PolicyProfile;
  budget?: number;
  budget_safe?: PolicyProfile;
  budget_dp_survival_prob?: number;
  playbook: PlaybookRow[];
  shopping_list: ActionUsage[];
  cost_by_milestone: MilestoneSpendRow[];
  expected_steps?: number;
  side_analysis?: SideCompletionAnalysis | null;
  flip_opportunities: FlipOpportunityRow[];
  pruned_methods?: string[];
  compute_backend?: ComputeMode;
}

export interface ConcreteMod {
  mod_id: string;
  side: AffixSide;
  primary_group: string;
  groups: string[];
  tier: number;
  required_level: number;
  tags: string[];
  fractured: boolean;
  crafted: boolean;
  desecrated: boolean;
}

export interface ConcreteItem {
  base_name: string;
  ilvl: number;
  rarity: ItemRarity;
  corrupted: boolean;
  mirrored: boolean;
  mods: ConcreteMod[];
  unrecognized_lines?: string[];
}

export interface NextActionAdvice {
  action_name: string;
  immediate_cost: number;
  expected_total_remaining_cost: number;
  notes: string;
}

export interface NextResponse {
  unit: string;
  exchange_rates?: ExchangeRates;
  item: ConcreteItem;
  abstract_state_label: string;
  abstract_policy_value: number;
  abstract_policy_value_formatted: string;
  solve_ms: number;
  cache_hit?: boolean;
  warnings: string[];
  advice: NextActionAdvice[];
}

export interface InspectClipboardResponse {
  base_item: string;
  item_class: string;
  ilvl: number;
  is_tablet: boolean;
  repoe_dir: string;
  item: ConcreteItem;
  default_spec: CraftSpec;
  mod_groups: ModGroupInfo[];
  matching_preset_ids: string[];
}

export interface RevealOption {
  mod_data: ConcreteMod;
  post_remaining_ev: number;
  is_goal_after: boolean;
  is_best: boolean;
}

export interface PendingReveal {
  action_name: string;
  side: AffixSide;
  can_reroll_echoes: boolean;
  floor_ilvl: number;
  options: RevealOption[];
}

export interface EmulateResponse {
  unit: string;
  item: ConcreteItem;
  is_goal: boolean;
  buy_cost: number;
  action_cost: number;
  summary_diff: string;
  pending_reveal?: PendingReveal | null;
  abstract_state_label: string;
  remaining_ev: number;
  remaining_ev_formatted: string;
  solve_ms: number;
  cache_hit: boolean;
  advice: NextActionAdvice[];
}

export interface EmulateAutoRunResponse {
  unit: string;
  item: ConcreteItem;
  reached_goal: boolean;
  steps_taken: number;
  resets: number;
  craft_spent: number;
  remaining_ev: number;
  solve_ms: number;
  action_counts: Record<string, number>;
  recent_log: string[];
  advice: NextActionAdvice[];
}

export interface TradeSearchResponse {
  url: string;
  query_id: string;
  total: number;
  cheapest_price?: string | null;
  raw_lowest_price?: string | null;
  price_fixer_warning?: string | null;
  sample_prices?: string[];
  league: string;
  mapped_filters: string[];
}

export interface SavedCustomCraft {
  id: string;
  name: string;
  savedAt: string;
  spec: CraftSpec;
}

export interface CompileGoalResponse {
  title: string;
  spec: CraftSpec;
  repoe_dir: string;
  explanation: string;
  estimated_output: string;
}

export interface ProfitScanTarget {
  preset_id: string;
  sell_price: number;
  budget?: number;
}

export interface ProfitScanRow {
  preset_id: string;
  title: string;
  base_item: string;
  ilvl: number;
  goal: string;
  optimal_entry: string;
  buy_cost: number;
  craft_ev: number;
  total_ev: number;
  total_ev_formatted: string;
  sell_price: number;
  expected_profit: number;
  expected_profit_formatted: string;
  roi_pct: number;
  p50_cost: number;
  p90_cost: number;
  prob_within_sell_price: number;
  first_action: string;
  solve_ms: number;
  warnings: string[];
  error?: string;
}

export interface ProfitScanResponse {
  unit: string;
  exchange_rates?: ExchangeRates;
  total_ms: number;
  rows: ProfitScanRow[];
}

export interface OverlayStatus {
  visible: boolean;
  watching_clipboard: boolean;
  active_preset_id?: string;
  hotkeys: string[];
}
