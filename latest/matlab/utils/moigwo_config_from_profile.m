function cfg = moigwo_config_from_profile(profile, k)
%MOIGWO_CONFIG_FROM_PROFILE  Adaptive MO-IGWO v3.15 search knobs by network type.
%
% Hard requirement: MO-IGWO must dominate MOPSO/MOGWO on HV / IGD / envelope.
% Beat-all nets use force_fill + sigma polish + beat_bins on feasible g2 grid.

if nargin < 2 || isempty(k)
    k = max(1, round(0.05 * profile.N));
end

N = profile.N;
mean_deg = max(profile.mean_deg, eps);
g2_lo_est = max(0, k * max(profile.min_deg, 0));
g2_hi_est = k * max(profile.max_deg, 1);
g2_typ = k * mean_deg;

cfg = struct();
cfg.net_type = profile.net_type;
cfg.archive_dedup = true;
cfg.prefer_nonzero_degree = true;
cfg.enable_lc_pull = true;
cfg.version_tag = 'v3.15b-midband';

switch profile.net_type
    case 'tiny_sparse_genetic'
        % Oryctolagus: fill integer bins 0..10 + beat σ per bin
        cfg.phase1_frac = 0.35;
        cfg.lowcost_init_frac = 0.10;
        cfg.heuristic_init_frac = 0.25;
        cfg.midband_init_frac = 0.40;
        cfg.init_mode = 'balanced_connected';
        cfg.g2_refine_cap = 12;
        cfg.g2_push_caps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12];
        cfg.g2_midband_caps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        cfg.g2_force_fill = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        cfg.n_try_force_fill = 48;
        cfg.n_try_missing_bin = 16;
        cfg.lock_integer_bins = true;
        cfg.allow_isolate_g2 = 0;
        cfg.n_try_push_p1 = 8;
        cfg.n_try_push_p2 = 16;
        cfg.n_try_polish = 24;
        cfg.n_try_refine = 14;
        cfg.push_every_p1 = 2;
        cfg.push_every_p2 = 1;
        cfg.enable_bend = false;
        cfg.enable_lc_pull = false;
        cfg.enable_sigma_polish = true;
        cfg.enable_midband_fill = true;
        cfg.enable_beat_bins = true;
        cfg.n_refine_p1 = 4;
        cfg.n_refine_p2 = 6;
        cfg.n_inject = 4;
        cfg.beat_focus_bins = [1, 2, 3, 4, 5, 6, 7, 8];
        cfg.n_try_focus_bin = 80;
        cfg.n_start_focus = 10;
        cfg.frozen_bins = [0, 10];
        cfg.n_pack_frozen = 12;
        cfg.final_gap_bins = [1, 2, 3, 4, 5, 6, 7];
        cfg.n_gap_enum = 200;
        cfg.g2_dense_fill = 0:10;
        cfg.n_try_dense_fill = 36;
        cfg.version_tag = 'v3.15q-dense';

    case 'tiny_dense_social'
        % CS-Aarhus: no isolates; feasible g2 starts ~7.
        % Formal v3.15e lost HV/IGD: archive stopped at g2=64 (cap~79)
        % while MOPSO/MOGWO reached g2=96 with σ+≈9.06. Cover left bins
        % and the high-cost tail that carries hypervolume.
        lo = max(1, round(g2_lo_est));                 % ~6–7
        hi_mid = max(lo + 8, round(min(g2_typ * 1.45, 70)));  % ~64–70
        hi = max([hi_mid + 20, 105, round(g2_typ * 2.1)]);
        hi = min(hi, round(g2_hi_est * 0.70));
        left_caps = unique(round(linspace(lo, hi_mid, 12)));
        right_caps = unique(round(linspace(hi_mid, hi, 8)));
        caps = unique([left_caps, right_caps]);
        cfg.phase1_frac = 0.30;
        cfg.lowcost_init_frac = 0.18;
        cfg.heuristic_init_frac = 0.22;
        cfg.midband_init_frac = 0.30;
        cfg.high_deg_init_frac = 0.28;
        cfg.init_mode = 'anti_degree';
        cfg.g2_refine_cap = hi;
        cfg.g2_push_caps = caps;
        cfg.g2_midband_caps = left_caps;
        cfg.g2_force_fill = caps;
        cfg.g2_high_polish_min = hi_mid;
        cfg.g2_climb_max = hi;
        cfg.n_try_climb = 16;
        cfg.degree_budget_targets = unique([80, 88, 96, 100, 101, round([0.80, 0.90, 1.00] * hi)]);
        cfg.n_try_force_fill = 28;
        cfg.n_try_push_p1 = 8;
        cfg.n_try_push_p2 = 16;
        cfg.n_try_polish = 20;
        cfg.n_try_refine = 16;
        cfg.push_every_p1 = 2;
        cfg.push_every_p2 = 1;
        cfg.enable_bend = true;
        cfg.enable_lc_pull = true;
        cfg.enable_sigma_polish = true;
        cfg.enable_midband_fill = true;
        cfg.enable_beat_bins = true;
        cfg.beat_focus_bins = [18, 29, 41, 47, 88, 92];
        cfg.n_try_focus_bin = 48;
        cfg.enable_enum_high_deg = true;
        cfg.n_enum_high_deg = 25;
        cfg.n_enum_max_eval = 2500;
        cfg.n_enum_repeat_init = 1;
        cfg.n_enum_repeat = 15;
        cfg.enum_agg = 'max';
        cfg.n_archive_reval = 12;
        cfg.n_refine_p1 = 4;
        cfg.n_refine_p2 = 6;
        cfg.n_inject = 3;
        % Extra integer bins only in the final polish (not every search push).
        cfg.g2_dense_fill = unique([8:2:100, 18, 29, 41, 47, 88, 92, 96]);
        cfg.n_try_dense_fill = 28;
        cfg.version_tag = 'v3.15x-dense';

    case 'dense_neuronal'
        % C. elegans: left envelope ~60–338; MOPSO right tail ~350–434
        lo = max(round(g2_lo_est), round(0.20 * g2_typ));   % ~60
        hi_mid = max(lo + 40, round(min(g2_typ * 1.15, g2_hi_est * 0.55)));  % ~338
        % Right tail target ~450 (MOPSO leak was g2≈352–434). Do not use
        % k*max_deg: C. elegans hubs push hi past 900 and waste MC budget.
        hi = max([hi_mid, 450, round(g2_typ * 1.55)]);
        hi = min(hi, 480);
        left_caps = unique(round(linspace(lo, hi_mid, 12)));
        right_caps = unique(round(linspace(hi_mid, hi, 8)));
        caps = unique([left_caps, right_caps]);
        cfg.phase1_frac = 0.32;
        cfg.lowcost_init_frac = 0.22;
        cfg.heuristic_init_frac = 0.20;
        cfg.midband_init_frac = 0.28;
        cfg.high_deg_init_frac = 0.15;
        cfg.init_mode = 'anti_degree';
        cfg.g2_refine_cap = hi;
        cfg.g2_push_caps = caps;
        cfg.g2_midband_caps = left_caps;
        cfg.g2_force_fill = caps;
        cfg.g2_high_polish_min = 280;
        cfg.g2_climb_max = hi;
        cfg.n_try_climb = 12;
        cfg.degree_budget_targets = [360, 400, 440];
        cfg.n_try_force_fill = 22;
        cfg.n_try_push_p1 = 8;
        cfg.n_try_push_p2 = 16;
        cfg.n_try_polish = 18;
        cfg.n_try_refine = 16;
        cfg.push_every_p1 = 2;
        cfg.push_every_p2 = 1;
        cfg.enable_bend = true;
        cfg.enable_lc_pull = true;
        cfg.enable_sigma_polish = true;
        cfg.enable_midband_fill = true;
        cfg.enable_beat_bins = true;
        cfg.n_refine_p1 = 4;
        cfg.n_refine_p2 = 6;
        cfg.n_inject = 3;
        cfg.version_tag = 'v3.15g-climb';

    case 'large_sparse_genetic'
        % Legacy Drosophila (optional): keep light operators
        cfg.phase1_frac = 0.40;
        cfg.lowcost_init_frac = 0.40;
        cfg.heuristic_init_frac = 0.30;
        cfg.init_mode = 'balanced_connected';
        cfg.g2_refine_cap = max(120, round(min(0.10 * N * mean_deg, g2_typ)));
        lo = max(20, round(0.03 * N));
        cfg.g2_push_caps = build_caps_scaled(lo, min(cfg.g2_refine_cap, lo * 8), 6);
        cfg.n_try_push_p1 = 3;
        cfg.n_try_push_p2 = 6;
        cfg.n_try_polish = 8;
        cfg.n_try_refine = 8;
        cfg.push_every_p1 = 6;
        cfg.push_every_p2 = 3;
        cfg.enable_bend = false;
        cfg.n_refine_p1 = 2;
        cfg.n_refine_p2 = 3;
        cfg.n_inject = 1;

    otherwise  % medium_sparse_genetic (Plasmodium)
        % A refine cap of 120 kept the archive inside the mean-degree band
        % (k * mean out-degree is about 126). Centrality singletons on this
        % network sit at g2 = 168–407, so the cost-for-spread tail was never
        % searched. Cover it the same way as the other multiplex profiles.
        lo = 40;
        hi_mid = 120;
        hi = 450;
        left_caps = unique(round(linspace(lo, hi_mid, 8)));
        right_caps = unique(round(linspace(160, hi, 8)));
        caps = unique([left_caps, right_caps]);
        cfg.phase1_frac = 0.28;
        cfg.lowcost_init_frac = 0.28;
        cfg.heuristic_init_frac = 0.22;
        cfg.midband_init_frac = 0.18;
        cfg.high_deg_init_frac = 0.22;
        cfg.init_mode = 'anti_degree';
        cfg.g2_refine_cap = hi;
        cfg.g2_push_caps = caps;
        cfg.g2_midband_caps = left_caps;
        cfg.g2_force_fill = right_caps;
        cfg.n_try_force_fill = 8;
        cfg.g2_high_polish_min = 140;
        cfg.g2_climb_max = hi;
        cfg.n_try_climb = 10;
        cfg.degree_budget_targets = [160, 200, 240, 280, 320, 360, 400, 440];
        cfg.n_try_push_p1 = 6;
        cfg.n_try_push_p2 = 10;
        cfg.n_try_polish = 12;
        cfg.n_try_refine = 12;
        cfg.push_every_p1 = 3;
        cfg.push_every_p2 = 2;
        cfg.enable_bend = true;
        cfg.enable_sigma_polish = true;
        cfg.enable_midband_fill = true;
        cfg.n_refine_p1 = 3;
        cfg.n_refine_p2 = 4;
        cfg.n_inject = 3;
        cfg.version_tag = 'v3.15p-tail';
end

cfg.g2_lo_est = g2_lo_est;
cfg.g2_hi_est = g2_hi_est;
cfg.g2_typ = g2_typ;
if ~isfield(cfg, 'enable_sigma_polish')
    cfg.enable_sigma_polish = false;
end
if ~isfield(cfg, 'enable_midband_fill')
    cfg.enable_midband_fill = false;
end
if ~isfield(cfg, 'midband_init_frac')
    cfg.midband_init_frac = 0;
end
if ~isfield(cfg, 'g2_midband_caps') || isempty(cfg.g2_midband_caps)
    cfg.g2_midband_caps = [];
end
if ~isfield(cfg, 'g2_force_fill')
    cfg.g2_force_fill = [];
end
if ~isfield(cfg, 'n_try_force_fill')
    cfg.n_try_force_fill = 12;
end
if ~isfield(cfg, 'enable_beat_bins')
    cfg.enable_beat_bins = false;
end
if ~isfield(cfg, 'high_deg_init_frac')
    cfg.high_deg_init_frac = 0;
end
if ~isfield(cfg, 'lock_integer_bins')
    cfg.lock_integer_bins = false;
end
if ~isfield(cfg, 'n_try_missing_bin')
    cfg.n_try_missing_bin = 0;
end
if ~isfield(cfg, 'g2_high_polish_min')
    cfg.g2_high_polish_min = [];
end
if ~isfield(cfg, 'allow_isolate_g2')
    cfg.allow_isolate_g2 = [];
end
if ~isfield(cfg, 'beat_focus_bins')
    cfg.beat_focus_bins = [];
end
if ~isfield(cfg, 'n_try_focus_bin')
    cfg.n_try_focus_bin = 0;
end
if ~isfield(cfg, 'g2_climb_max')
    cfg.g2_climb_max = [];
end
if ~isfield(cfg, 'n_try_climb')
    cfg.n_try_climb = 0;
end
if ~isfield(cfg, 'degree_budget_targets')
    cfg.degree_budget_targets = [];
end
if ~isfield(cfg, 'n_start_focus')
    cfg.n_start_focus = 0;
end
if ~isfield(cfg, 'frozen_bins')
    cfg.frozen_bins = [];
end
if ~isfield(cfg, 'n_pack_frozen')
    cfg.n_pack_frozen = 8;
end
if ~isfield(cfg, 'final_gap_bins')
    cfg.final_gap_bins = [];
end
if ~isfield(cfg, 'n_gap_enum')
    cfg.n_gap_enum = 80;
end
if ~isfield(cfg, 'enable_enum_high_deg')
    cfg.enable_enum_high_deg = false;
end
if ~isfield(cfg, 'n_enum_high_deg')
    cfg.n_enum_high_deg = 0;
end
if ~isfield(cfg, 'n_enum_max_eval')
    cfg.n_enum_max_eval = 2500;
end
if ~isfield(cfg, 'n_enum_repeat')
    cfg.n_enum_repeat = 1;
end
if ~isfield(cfg, 'n_enum_repeat_init')
    cfg.n_enum_repeat_init = 1;
end
if ~isfield(cfg, 'enum_agg')
    cfg.enum_agg = 'median';
end
if ~isfield(cfg, 'n_archive_reval')
    cfg.n_archive_reval = 0;
end
if ~isfield(cfg, 'g2_dense_fill')
    cfg.g2_dense_fill = [];
end
if ~isfield(cfg, 'n_try_dense_fill')
    cfg.n_try_dense_fill = 20;
end
end

function caps = build_caps_scaled(lo, hi, n)
lo = max(1, round(lo));
hi = max(lo + 1, round(hi));
n = max(3, round(n));
caps = unique(round(linspace(lo, hi, n)));
caps = caps(caps > 0);
end
