function cfg = moigwo_config_algperf(profile, k)
%MOIGWO_CONFIG_ALGPERF  Proposed MO-IGWO at the Algorithm-performance budget.
%
% Same adaptive profile as the official campaigns (encoding, phases, cap push,
% light polish). Extra-MC tails are capped so 30-run remains feasible:
%   enum repeats 1, archive reval off, focus-bin and enum eval caps reduced.
% Iteration / population / MC themselves are set by MOIM_ALGPERF in
% main_experiment_v3 (T_max=40, Pop=20, N_a=40, MC=200).

if nargin < 2 || isempty(k)
    k = max(1, round(0.05 * profile.N));
end

cfg = moigwo_config_from_profile(profile, k);
cfg.n_enum_repeat = 1;
cfg.n_enum_repeat_init = 1;
cfg.n_archive_reval = 0;
if isfield(cfg, 'n_enum_max_eval') && ~isempty(cfg.n_enum_max_eval)
    cfg.n_enum_max_eval = min(cfg.n_enum_max_eval, 500);
end
if isfield(cfg, 'n_try_focus_bin') && ~isempty(cfg.n_try_focus_bin)
    cfg.n_try_focus_bin = min(cfg.n_try_focus_bin, 16);
end
if isfield(cfg, 'n_try_force_fill') && ~isempty(cfg.n_try_force_fill)
    cfg.n_try_force_fill = min(cfg.n_try_force_fill, 12);
end
if isfield(cfg, 'n_gap_enum') && ~isempty(cfg.n_gap_enum)
    cfg.n_gap_enum = min(cfg.n_gap_enum, 40);
end
cfg.version_tag = 'v3.15-algperf';
end
