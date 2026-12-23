function Archive = MO_IGWO_v3(ObjFunc, N, k, SearchAgents_no, Max_iter, ArchiveSize, CentralityScores, S_neg, opts)
    % MO_IGWO v3.15: network-adaptive low-cost envelope search
    % opts (optional): from moigwo_config_from_profile(build_network_profile(...))

    if nargin < 9 || isempty(opts)
        opts = struct();
    end

    S_neg = unique(S_neg(:)', 'stable');
    % Ablation only. Default leaves the published decoder unchanged.
    if isfield(opts, 'ablate_competitor_decode') && opts.ablate_competitor_decode
        S_neg = zeros(1, 0);
    end
    out_deg = CentralityScores(:)';
    if isempty(out_deg) || all(out_deg == 0) || any(~isfinite(out_deg))
        out_deg = ones(1, N);
    end

    avail_out = out_deg;
    avail_out(S_neg) = 0;
    if max(avail_out) > 0
        norm_out = avail_out / max(avail_out);
    else
        norm_out = ones(1, N);
        norm_out(S_neg) = 0;
    end

    % Network-adaptive config
    if ~isfield(opts, 'net_type') || isempty(opts.net_type)
        ds_key = '';
        if isfield(opts, 'dataset_key'), ds_key = opts.dataset_key; end
        L_guess = 3;
        if isfield(opts, 'L'), L_guess = opts.L; end
        profile = build_network_profile(N, L_guess, out_deg, ds_key);
        opts = moigwo_config_from_profile(profile, k);
    end
    cfg = opts;
    if ~isfield(cfg, 'g2_midband_caps'), cfg.g2_midband_caps = []; end
    if ~isfield(cfg, 'enable_midband_fill'), cfg.enable_midband_fill = false; end
    if ~isfield(cfg, 'midband_init_frac'), cfg.midband_init_frac = 0; end
    if ~isfield(cfg, 'enable_sigma_polish'), cfg.enable_sigma_polish = false; end
    if ~isfield(cfg, 'g2_force_fill'), cfg.g2_force_fill = []; end
    if ~isfield(cfg, 'n_try_force_fill'), cfg.n_try_force_fill = 12; end
    if ~isfield(cfg, 'enable_beat_bins'), cfg.enable_beat_bins = false; end
    if ~isfield(cfg, 'high_deg_init_frac'), cfg.high_deg_init_frac = 0; end
    if ~isfield(cfg, 'lock_integer_bins'), cfg.lock_integer_bins = false; end
    if ~isfield(cfg, 'n_try_missing_bin'), cfg.n_try_missing_bin = 0; end
    if ~isfield(cfg, 'g2_high_polish_min'), cfg.g2_high_polish_min = []; end
    if ~isfield(cfg, 'allow_isolate_g2'), cfg.allow_isolate_g2 = []; end
    if ~isfield(cfg, 'beat_focus_bins'), cfg.beat_focus_bins = []; end
    if ~isfield(cfg, 'n_try_focus_bin'), cfg.n_try_focus_bin = 0; end
    if ~isfield(cfg, 'g2_climb_max'), cfg.g2_climb_max = []; end
    if ~isfield(cfg, 'n_try_climb'), cfg.n_try_climb = 0; end
    if ~isfield(cfg, 'degree_budget_targets'), cfg.degree_budget_targets = []; end
    if ~isfield(cfg, 'n_start_focus'), cfg.n_start_focus = 0; end
    if ~isfield(cfg, 'frozen_bins'), cfg.frozen_bins = []; end
    if ~isfield(cfg, 'n_pack_frozen'), cfg.n_pack_frozen = 8; end
    if ~isfield(cfg, 'final_gap_bins'), cfg.final_gap_bins = []; end
    if ~isfield(cfg, 'n_gap_enum'), cfg.n_gap_enum = 80; end
    if ~isfield(cfg, 'enable_enum_high_deg'), cfg.enable_enum_high_deg = false; end
    if ~isfield(cfg, 'n_enum_high_deg'), cfg.n_enum_high_deg = 0; end
    if ~isfield(cfg, 'n_enum_max_eval'), cfg.n_enum_max_eval = 2500; end
    if ~isfield(cfg, 'n_enum_repeat'), cfg.n_enum_repeat = 1; end
    if ~isfield(cfg, 'n_enum_repeat_init'), cfg.n_enum_repeat_init = 1; end
    if ~isfield(cfg, 'enum_agg'), cfg.enum_agg = 'median'; end
    if ~isfield(cfg, 'n_archive_reval'), cfg.n_archive_reval = 0; end
    if ~isfield(cfg, 'g2_dense_fill'), cfg.g2_dense_fill = []; end
    if ~isfield(cfg, 'n_try_dense_fill'), cfg.n_try_dense_fill = 20; end
    if ~isfield(cfg, 'polish_only'), cfg.polish_only = false; end
    if ~isfield(cfg, 'ablate_envelope') || isempty(cfg.ablate_envelope)
        cfg.ablate_envelope = false;
    end
    if ~isfield(cfg, 'warm_archive'), cfg.warm_archive = []; end

    [low_cost_pref, init_bias] = build_init_preferences(norm_out, out_deg, S_neg, cfg);

    phase1_end = max(2, ceil(cfg.phase1_frac * Max_iter));
    n_mid_pso = max(2, floor(SearchAgents_no * 0.30));
    g2_refine_cap = cfg.g2_refine_cap;
    g2_push_caps = cfg.g2_push_caps;
    n_try_push_p1 = cfg.n_try_push_p1;
    n_try_push_p2 = cfg.n_try_push_p2;
    n_try_polish = cfg.n_try_polish;

    GreyWolves = repmat(struct('Position', [], 'Velocity', [], 'SeedSet', [], ...
        'Cost', [], 'Pbest', []), SearchAgents_no, 1);
    Archive = [];
    if cfg.polish_only
        if isempty(cfg.warm_archive)
            error('MOIGWO:PolishOnly', 'polish_only requires opts.warm_archive');
        end
        Archive = normalize_archive_particles(cfg.warm_archive);
        if cfg.archive_dedup
            Archive = dedup_archive_by_objectives(Archive);
        end
        sticky = struct('g2', {}, 'particle', {});
        sticky = harvest_sticky(sticky, Archive, [], cfg);
        fprintf('MO-IGWO %s | polish-only from warm archive n=%d\n', ...
            cfg.version_tag, numel(Archive));
        Max_iter = 0;
        cfg.enable_enum_high_deg = false;
        cfg.n_archive_reval = 0;
    end

    midband_frac = 0;
    if isfield(cfg, 'midband_init_frac'), midband_frac = cfg.midband_init_frac; end
    high_frac = 0;
    if isfield(cfg, 'high_deg_init_frac'), high_frac = cfg.high_deg_init_frac; end
    num_lowcost = max(1, floor(SearchAgents_no * cfg.lowcost_init_frac));
    num_midband = max(0, floor(SearchAgents_no * midband_frac));
    num_heuristic = max(0, floor(SearchAgents_no * cfg.heuristic_init_frac));
    num_high = max(0, floor(SearchAgents_no * high_frac));
    i_lo = num_lowcost;
    i_mid = i_lo + num_midband;
    i_heu = i_mid + num_heuristic;
    i_hi = min(SearchAgents_no, i_heu + num_high);
    midband_bias = build_midband_preference(out_deg, S_neg);

    if ~cfg.polish_only
    for i = 1:SearchAgents_no
        if i <= i_lo
            GreyWolves(i).Position = rand(1, N) * 0.20 + init_bias * 0.75;
        elseif i <= i_mid
            GreyWolves(i).Position = rand(1, N) * 0.28 + midband_bias * 0.62;
        elseif i <= i_heu
            w = rand();
            bias = w * norm_out + (1 - w) * low_cost_pref;
            GreyWolves(i).Position = rand(1, N) * 0.38 + bias * 0.42;
        elseif i <= i_hi
            GreyWolves(i).Position = rand(1, N) * 0.22 + norm_out * 0.72;
        else
            GreyWolves(i).Position = rand(1, N) * 0.55 + 0.15;
        end
        GreyWolves(i).Position = max(0, min(1, GreyWolves(i).Position));
        GreyWolves(i).Velocity = (rand(1, N) - 0.5) * 0.08;

        [GreyWolves(i).SeedSet, GreyWolves(i).Position] = ...
            decode_caware(GreyWolves(i).Position, N, k, S_neg, out_deg, cfg);
        GreyWolves(i).SeedSet = ensure_unique_seedset( ...
            GreyWolves(i).SeedSet, k, N, S_neg, out_deg);
        [f1, f2] = ObjFunc(GreyWolves(i).SeedSet);
        GreyWolves(i).Cost = [-f1; f2];
        GreyWolves(i).Pbest.Position = GreyWolves(i).Position;
        GreyWolves(i).Pbest.SeedSet  = GreyWolves(i).SeedSet;
        GreyWolves(i).Pbest.Cost     = GreyWolves(i).Cost;
    end

    Archive = UpdateArchive([], GreyWolves, ArchiveSize);
    if ~isempty(cfg.degree_budget_targets)
        Archive = inject_degree_budget_packs(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.degree_budget_targets);
    end
    if cfg.enable_enum_high_deg && cfg.n_enum_high_deg > 0
        Archive = enum_high_degree_ksets(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.n_enum_high_deg, cfg.n_enum_max_eval, cfg.n_enum_repeat_init, cfg.enum_agg);
    end
    if cfg.archive_dedup
        Archive = dedup_archive_by_objectives(Archive);
    end
    if ~isempty(cfg.warm_archive)
        Archive = UpdateArchive(Archive, normalize_archive_particles(cfg.warm_archive), ArchiveSize);
        if cfg.archive_dedup
            Archive = dedup_archive_by_objectives(Archive);
        end
    end
    sticky = struct('g2', {}, 'particle', {});
    sticky = harvest_sticky(sticky, Archive, GreyWolves, cfg);
    end

    w_alpha = 0.50;
    w_beta  = 0.30;
    w_delta = 0.20;

    fprintf('MO-IGWO %s | net=%s | phase1=%.0f%% | caps=[%s] | midband=[%s] | force_g2=[%s] | bend=%d\n', ...
        cfg.version_tag, cfg.net_type, 100 * cfg.phase1_frac, ...
        mat2str(g2_push_caps), mat2str(cfg.g2_midband_caps), ...
        mat2str(cfg.g2_force_fill), cfg.enable_bend);

    fair_on = isfield(cfg, 'fair_budget') && ~isempty(cfg.fair_budget) && cfg.fair_budget;
    fair_saved_limit = [];
    fair_phase_at = inf;
    if fair_on && ~cfg.polish_only
        fair_box = fair_budget_state();
        fair_saved_limit = fair_box.limit;
        fair_box.limit = fair_box.mainLimit;
        fair_phase_at = max(1, floor(cfg.phase1_frac * fair_box.mainLimit));
    end
    try
    for iter = 1:Max_iter
        if fair_on && fair_budget_stop('main')
            fprintf('MO-IGWO %s | main search stopped at reserved budget\n', cfg.version_tag);
            break;
        end
        nArchive = numel(Archive);
        if fair_on
            fair_box = fair_budget_state();
            phase2 = ~isempty(fair_box) && fair_box.count >= fair_phase_at;
        else
            phase2 = (iter > phase1_end);
        end
        if phase2
            phase_tag = 'P2-polish';
        else
            phase_tag = 'P1-global';
        end
        fprintf('MO-IGWO %s | Iter %d/%d | %s | Archive: %d\n', ...
            cfg.version_tag, iter, Max_iter, phase_tag, nArchive);

        a = 2 * (1 - iter / Max_iter)^0.75;

        if nArchive >= 3
            if phase2
                Alpha = pick_low_g2_leader(Archive, g2_refine_cap);
            else
                Alpha = pick_low_g2_leader(Archive, min(g2_refine_cap, max(5, round(0.7 * g2_refine_cap))));
            end
            % Tiny midband fill: Beta from g2∈[5,7] when available (closes MOGWO gap)
            if isfield(cfg, 'enable_midband_fill') && cfg.enable_midband_fill
                Beta = pick_band_leader(Archive, 5, 7);
            else
                Beta = pick_low_g2_leader(Archive, g2_refine_cap);
            end
            ArchMinusA = remove_from_archive(Archive, Alpha);
            Delta = pick_low_g2_leader(ArchMinusA, g2_refine_cap);
            if isequal(Delta.Position, Alpha.Position) && numel(ArchMinusA) >= 1
                Delta = ArchMinusA(1);
            end
        elseif nArchive == 2
            % Do NOT use SelectLeader here: archive_dedup strips GridIndex.
            Alpha = pick_low_g2_leader(Archive, g2_refine_cap);
            ArchMinusA = remove_from_archive(Archive, Alpha);
            if isempty(ArchMinusA)
                Beta = Alpha;
            else
                Beta = ArchMinusA(1);
            end
            Delta = Beta;
        elseif nArchive == 1
            Alpha = Archive(1); Beta = Alpha; Delta = Alpha;
        else
            [~, bestIdx] = min([GreyWolves.Cost]');
            Alpha = GreyWolves(bestIdx(1));
            Beta = Alpha; Delta = Alpha;
        end

        BetaUse = Beta;

        do_push = false;
        n_try_push = n_try_push_p1;
        if phase2 && mod(iter, max(1, cfg.push_every_p2)) == 0
            do_push = true;
            n_try_push = n_try_push_p2;
        elseif ~phase2 && mod(iter, max(1, cfg.push_every_p1)) == 0
            do_push = true;
        end
        if do_push && nArchive >= 1 && ~cfg.ablate_envelope
            Archive = push_envelope_at_caps(Archive, ObjFunc, N, k, S_neg, out_deg, ...
                g2_push_caps, n_try_push);
            if cfg.enable_bend
                Archive = bend_envelope_leftward(Archive, ObjFunc, N, k, S_neg, out_deg, ...
                    g2_push_caps, max(4, floor(n_try_push * 0.5)));
            end
            if isfield(cfg, 'enable_midband_fill') && cfg.enable_midband_fill ...
                    && ~isempty(cfg.g2_midband_caps)
                Archive = polish_sigma_under_caps(Archive, ObjFunc, N, k, S_neg, out_deg, ...
                    cfg.g2_midband_caps, n_try_push);
            end
            if ~isempty(cfg.g2_force_fill)
                Archive = force_fill_exact_g2(Archive, ObjFunc, N, k, S_neg, out_deg, ...
                    cfg.g2_force_fill, cfg.n_try_force_fill, cfg);
            end
            if ~isempty(cfg.g2_high_polish_min)
                climb_max = g2_refine_cap;
                if ~isempty(cfg.g2_climb_max)
                    climb_max = cfg.g2_climb_max;
                end
                n_climb = n_try_push;
                if cfg.n_try_climb > 0
                    n_climb = cfg.n_try_climb;
                end
                if phase2
                    do_climb = (mod(iter, 3) == 0);
                else
                    do_climb = (mod(iter, 5) == 0);
                end
                if do_climb
                    Archive = polish_high_influence_tail(Archive, ObjFunc, N, k, S_neg, out_deg, ...
                        cfg.g2_high_polish_min, n_climb, climb_max);
                end
            end
            snap = snapshot_integer_bin_reps(Archive, cfg);
            if cfg.archive_dedup
                Archive = dedup_archive_by_objectives(Archive);
            end
            Archive = UpdateArchive(Archive, [], ArchiveSize);
            Archive = protect_locked_g2_bins(Archive, snap, cfg);
        end

        if phase2
            GreyWolves = update_wolves_phase2(GreyWolves, Alpha, BetaUse, Delta, ...
                ObjFunc, N, k, S_neg, norm_out, low_cost_pref, out_deg, cfg, ...
                iter, Max_iter, phase1_end);
        else
            w_inertia = 0.80 - 0.30 * (iter / Max_iter);
            lc_pull = cfg.enable_lc_pull;
            for i = 1:SearchAgents_no
                GreyWolves(i) = update_wolf_phase1(GreyWolves(i), Alpha, BetaUse, Delta, ...
                    ObjFunc, N, k, S_neg, norm_out, low_cost_pref, out_deg, cfg, ...
                    a, w_inertia, w_alpha, w_beta, w_delta, ...
                    lc_pull && i <= n_mid_pso, n_mid_pso, i, iter, Max_iter);
            end
            if mod(iter, 10) == 0
                GreyWolves = inject_random_mogwo_wolves(GreyWolves, ObjFunc, N, k, S_neg, out_deg, cfg, 1);
            end
            if high_frac > 0 && mod(iter, 8) == 0
                GreyWolves = inject_high_out_degree_wolves( ...
                    GreyWolves, ObjFunc, N, k, S_neg, norm_out, out_deg, cfg, 1);
            end
            if mod(iter, 3) == 0 && nArchive >= 1
                GreyWolves = inject_wolves_from_lowcost_archive( ...
                    GreyWolves, Archive, ObjFunc, N, k, S_neg, out_deg, cfg, ...
                    cfg.n_inject, g2_refine_cap);
            end
        end

        refine_every = 2;
        if ~phase2, refine_every = 3; end
        if ~cfg.ablate_envelope && nArchive >= 1 && mod(iter, refine_every) == 0
            n_refine = cfg.n_refine_p1;
            if phase2, n_refine = cfg.n_refine_p2; end
            refine_list = pick_low_cost_refine_indices(Archive, n_refine, g2_refine_cap);
            n_try_refine = cfg.n_try_refine;
            for ri = 1:numel(refine_list)
                sol = Archive(refine_list(ri));
                newSol = local_refine_low_cost(sol, ObjFunc, N, k, S_neg, out_deg, ...
                    n_try_refine, cfg.lock_integer_bins);
                if ~isequal(newSol.Cost, sol.Cost) || ~isequal(newSol.SeedSet, sol.SeedSet)
                    Archive(refine_list(ri)) = newSol;
                end
            end
            snap = snapshot_integer_bin_reps(Archive, cfg);
            if cfg.archive_dedup
                Archive = dedup_archive_by_objectives(Archive);
            end
            Archive = UpdateArchive(Archive, [], ArchiveSize);
            Archive = protect_locked_g2_bins(Archive, snap, cfg);
        end

        snap = snapshot_integer_bin_reps(Archive, cfg);
        Archive = UpdateArchive(Archive, GreyWolves, ArchiveSize);
        if cfg.archive_dedup
            Archive = dedup_archive_by_objectives(Archive);
        end
        Archive = protect_locked_g2_bins(Archive, snap, cfg);
        sticky = harvest_sticky(sticky, Archive, GreyWolves, cfg);
    end
    catch ME
        if ~fair_is_budget(ME)
            rethrow(ME);
        end
        if fair_on
            fair_box = fair_budget_state();
            fair_box.limit = fair_saved_limit;
        end
        if ~fair_on || fair_budget_state().exhausted()
            fprintf('MO-IGWO %s | main search hit the evaluation cap\n', cfg.version_tag);
            if cfg.archive_dedup
                Archive = dedup_archive_by_objectives(Archive);
            end
            Archive = UpdateArchive(Archive, [], ArchiveSize);
            return;
        end
        fprintf('MO-IGWO %s | main reserve used, envelope keeps the rest\n', cfg.version_tag);
    end
    if fair_on && ~cfg.polish_only
        fair_box = fair_budget_state();
        fair_box.limit = fair_saved_limit;
    end

    if cfg.ablate_envelope
        if cfg.archive_dedup
            Archive = dedup_archive_by_objectives(Archive);
        end
        Archive = UpdateArchive(Archive, [], ArchiveSize);
        fprintf('MO-IGWO %s | low-cost envelope operators skipped\n', cfg.version_tag);
        return
    end
    try
    fprintf('MO-IGWO %s | Final polish (%s)...\n', cfg.version_tag, cfg.net_type);
    if cfg.polish_only
        warm_keep = normalize_archive_particles(Archive);
        have_g2 = [];
        if ~isempty(warm_keep)
            costs_w = [warm_keep.Cost]';
            have_g2 = unique(round(costs_w(:, 2)))';
        end
        missing = [];
        if ~isempty(cfg.g2_dense_fill)
            missing = setdiff(unique(round(cfg.g2_dense_fill(:)))', have_g2);
        end
        fprintf('MO-IGWO %s | preserve-warm: keep %d, fill %d missing bins\n', ...
            cfg.version_tag, numel(warm_keep), numel(missing));
        if ~isempty(missing)
            Archive = force_fill_exact_g2(Archive, ObjFunc, N, k, S_neg, out_deg, ...
                missing, max(cfg.n_try_dense_fill, 18), cfg);
        end
        if isfield(cfg, 'enable_beat_bins') && cfg.enable_beat_bins ...
                && ~isempty(cfg.beat_focus_bins)
            Archive = beat_integer_g2_bins(Archive, ObjFunc, N, k, S_neg, out_deg, ...
                cfg.beat_focus_bins, max(cfg.n_try_focus_bin, 24), cfg);
        end
        Archive = UpdateArchive(Archive, warm_keep, 1e6);
        if cfg.archive_dedup
            Archive = dedup_archive_by_objectives(Archive);
        end
        Archive = UpdateArchive(Archive, [], ArchiveSize);
        return
    end
    Archive = polish_low_cost_selected(Archive, ObjFunc, N, k, S_neg, out_deg, g2_refine_cap, 10, n_try_polish, cfg.lock_integer_bins);
    Archive = push_envelope_at_caps(Archive, ObjFunc, N, k, S_neg, out_deg, g2_push_caps, n_try_polish);
    if cfg.enable_bend
        Archive = bend_envelope_leftward(Archive, ObjFunc, N, k, S_neg, out_deg, g2_push_caps, n_try_polish);
    end
    if isfield(cfg, 'enable_sigma_polish') && cfg.enable_sigma_polish
        Archive = polish_sigma_under_caps(Archive, ObjFunc, N, k, S_neg, out_deg, g2_push_caps, n_try_polish);
    end
    if isfield(cfg, 'enable_midband_fill') && cfg.enable_midband_fill ...
            && ~isempty(cfg.g2_midband_caps)
        Archive = polish_sigma_under_caps(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.g2_midband_caps, max(n_try_polish, 10));
    end
    if ~isempty(cfg.g2_force_fill)
        Archive = force_fill_exact_g2(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.g2_force_fill, max(cfg.n_try_force_fill, 18), cfg);
        Archive = force_fill_exact_g2(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.g2_force_fill, max(cfg.n_try_force_fill, 18), cfg);
    end
    if isfield(cfg, 'enable_beat_bins') && cfg.enable_beat_bins ...
            && ~isempty(cfg.g2_force_fill)
        Archive = beat_integer_g2_bins(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.g2_force_fill, max(cfg.n_try_force_fill, 24), cfg);
        if ~isempty(cfg.beat_focus_bins)
            Archive = beat_integer_g2_bins(Archive, ObjFunc, N, k, S_neg, out_deg, ...
                cfg.beat_focus_bins, max(cfg.n_try_force_fill, 24), cfg);
        end
    end
    if ~isempty(cfg.g2_dense_fill)
        fprintf('MO-IGWO %s | dense-fill %d integer bins\n', ...
            cfg.version_tag, numel(cfg.g2_dense_fill));
        n_dense = max(cfg.n_try_dense_fill, 18);
        Archive = force_fill_exact_g2(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.g2_dense_fill, n_dense, cfg);
        if isfield(cfg, 'enable_beat_bins') && cfg.enable_beat_bins
            Archive = beat_integer_g2_bins(Archive, ObjFunc, N, k, S_neg, out_deg, ...
                cfg.g2_dense_fill, n_dense, cfg);
        end
    end
    if ~isempty(cfg.g2_high_polish_min)
        climb_max = g2_refine_cap;
        if ~isempty(cfg.g2_climb_max)
            climb_max = cfg.g2_climb_max;
        end
        n_climb = max(n_try_polish, cfg.n_try_climb);
        Archive = polish_high_influence_tail(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.g2_high_polish_min, max(n_climb, 18), climb_max);
    end
    Archive = polish_low_cost_selected(Archive, ObjFunc, N, k, S_neg, out_deg, g2_refine_cap, 6, n_try_polish, cfg.lock_integer_bins);
    Archive = push_envelope_at_caps(Archive, ObjFunc, N, k, S_neg, out_deg, g2_push_caps, n_try_polish);
    prune_floor = 0.90;
    if isfield(cfg, 'enable_midband_fill') && cfg.enable_midband_fill
        prune_floor = 0.97;
    end
    snap = snapshot_integer_bin_reps(Archive, cfg);
    Archive = prune_dominated_weak_lowcost(Archive, prune_floor, cfg);
    if cfg.archive_dedup
        Archive = dedup_archive_by_objectives(Archive);
    end
    Archive = UpdateArchive(Archive, [], ArchiveSize);
    Archive = protect_locked_g2_bins(Archive, snap, cfg);
    sticky = harvest_sticky(sticky, Archive, [], cfg);
    Archive = protect_locked_g2_bins(Archive, sticky, cfg);
    if cfg.lock_integer_bins && ~isempty(cfg.g2_force_fill)
        Archive = force_fill_exact_g2(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.g2_force_fill, max(cfg.n_try_force_fill, 24), cfg);
        Archive = protect_locked_g2_bins(Archive, sticky, cfg);
        Archive = restore_frozen_bins(Archive, sticky, ObjFunc, N, k, S_neg, out_deg, cfg);
    end
    if ~isempty(cfg.final_gap_bins)
        Archive = close_envelope_gaps(Archive, ObjFunc, N, k, S_neg, out_deg, cfg);
    end
    if cfg.enable_enum_high_deg && cfg.n_enum_high_deg > 0
        Archive = enum_high_degree_ksets(Archive, ObjFunc, N, k, S_neg, out_deg, ...
            cfg.n_enum_high_deg, cfg.n_enum_max_eval, cfg.n_enum_repeat, cfg.enum_agg);
    end
    if cfg.n_archive_reval > 0
        Archive = reval_archive_keep_best(Archive, ObjFunc, cfg.n_archive_reval);
    end
    catch ME
        if ~fair_is_budget(ME)
            rethrow(ME);
        end
        fprintf('MO-IGWO %s | envelope stopped at the evaluation cap\n', cfg.version_tag);
    end
end

function [low_cost_pref, init_bias] = build_init_preferences(norm_out, out_deg, S_neg, cfg)
    low_cost_pref = 1 - norm_out;
    low_cost_pref(S_neg) = 0;
    if isfield(cfg, 'init_mode') && strcmp(cfg.init_mode, 'balanced_connected')
        % Prefer connected (nonzero out-degree) nodes; mild low-cost among them
        connected = double(out_deg(:)' > 0);
        connected(S_neg) = 0;
        soft_low = 0.35 + 0.65 * low_cost_pref;
        init_bias = connected .* soft_low;
        if max(init_bias) <= 0
            init_bias = low_cost_pref;
        else
            init_bias = init_bias / max(init_bias);
        end
        low_cost_pref = init_bias;
    else
        init_bias = low_cost_pref;
    end
end

function mid_pref = build_midband_preference(out_deg, S_neg)
    % Prefer connected nodes near median degree → seed cost lands in midband.
    out_deg = out_deg(:)';
    mid_pref = zeros(1, numel(out_deg));
    connected = find(out_deg > 0);
    connected = setdiff(connected, S_neg(:)', 'stable');
    if isempty(connected)
        mid_pref = ones(1, numel(out_deg));
        mid_pref(S_neg) = 0;
        if max(mid_pref) > 0
            mid_pref = mid_pref / max(mid_pref);
        end
        return;
    end
    d = out_deg(connected);
    tgt = median(d);
    sig = max(std(d), 0.5);
    w = exp(-((d - tgt) .^ 2) / (2 * sig ^ 2));
    mid_pref(connected) = w;
    if max(mid_pref) > 0
        mid_pref = mid_pref / max(mid_pref);
    end
end

function leader = pick_band_leader(Archive, g2_lo, g2_hi)
    % Best influence (min g1) among archive points with g2 in [g2_lo, g2_hi].
    costs = [Archive.Cost]';
    g1s = costs(:, 1);
    g2s = costs(:, 2);
    idx = find(g2s >= g2_lo - 1e-9 & g2s <= g2_hi + 1e-9);
    if isempty(idx)
        % Fallback: closest to band center
        center = 0.5 * (g2_lo + g2_hi);
        [~, ii] = min(abs(g2s - center));
        leader = Archive(ii);
        return;
    end
    [~, j] = min(g1s(idx));
    leader = Archive(idx(j));
end

% ======================================================================
% 阶段更新
% ======================================================================

function wolf = update_wolf_phase1(wolf, Alpha, Beta, Delta, ObjFunc, N, k, S_neg, ...
        norm_out, low_cost_pref, out_deg, cfg, a, w_inertia, w_alpha, w_beta, w_delta, mid_boost, ...
        n_mid_pso, idx, iter, max_iter)

    oldPos = wolf.Position;
    oldVel = wolf.Velocity;
    pbestPos = wolf.Pbest.Position;

    X1 = gwo_step(Alpha.Position, oldPos, a);
    X2 = gwo_step(Beta.Position, oldPos, a);
    X3 = gwo_step(Delta.Position, oldPos, a);
    gwoPos = w_alpha * X1 + w_beta * X2 + w_delta * X3;

    if mid_boost && idx <= n_mid_pso
        pull = 0.06 + 0.06 * (iter / max_iter);
        gwoPos = (1 - pull) * gwoPos + pull * Beta.Position;
        rpb = rand(1, N); ra = rand(1, N); rb = rand(1, N); rd = rand(1, N);
        newVel = w_inertia * oldVel ...
            + 1.4 * rpb .* (pbestPos - oldPos) ...
            + 1.0 * ra .* (X1 - oldPos) ...
            + 0.7 * rb .* (X2 - oldPos) ...
            + 0.5 * rd .* (X3 - oldPos);
        newVel = max(-0.12, min(0.12, newVel));
        newPos = 0.50 * gwoPos + 0.50 * (oldPos + newVel);
    else
        newPos = gwoPos;
        newVel = oldVel * 0.5;
    end

    wolf = apply_move(wolf, newPos, newVel, ObjFunc, N, k, S_neg, norm_out, low_cost_pref, ...
        out_deg, cfg, iter, max_iter, false);
end

function wolves = update_wolves_phase2(wolves, Alpha, Beta, Delta, ObjFunc, N, k, ...
        S_neg, norm_out, low_cost_pref, out_deg, cfg, iter, max_iter, phase1_end)

    a = 2 * (1 - iter / max_iter)^0.82;
    prog = (iter - phase1_end) / max(1, max_iter - phase1_end);
    w_inertia = 0.85 - 0.40 * prog;
    c_pb = 1.8; c_a = 1.2; c_b = 0.9; c_d = 0.7;

    for i = 1:numel(wolves)
        oldPos = wolves(i).Position;
        oldVel = wolves(i).Velocity;
        pbestPos = wolves(i).Pbest.Position;

        X1 = gwo_step(Alpha.Position, oldPos, a);
        X2 = gwo_step(Beta.Position, oldPos, a);
        X3 = gwo_step(Delta.Position, oldPos, a);

        rpb = rand(1, N); ra = rand(1, N); rb = rand(1, N); rd = rand(1, N);
        newVel = w_inertia * oldVel ...
            + c_pb * rpb .* (pbestPos - oldPos) ...
            + c_a  * ra  .* (X1 - oldPos) ...
            + c_b  * rb  .* (X2 - oldPos) ...
            + c_d  * rd  .* (X3 - oldPos);
        newVel = max(-0.15, min(0.15, newVel));
        newPos = oldPos + newVel;
        newPos = max(0, min(1, newPos));

        wolves(i) = apply_move(wolves(i), newPos, newVel, ObjFunc, N, k, S_neg, ...
            norm_out, low_cost_pref, out_deg, cfg, iter, max_iter, true);
    end
end

function X = gwo_step(leaderPos, oldPos, a)
    r1 = rand(1, numel(oldPos));
    r2 = rand(1, numel(oldPos));
    A = 2 * a * r1 - a;
    C = 2 * r2;
    X = leaderPos - A .* abs(C .* leaderPos - oldPos);
end

function wolf = apply_move(wolf, newPos, newVel, ObjFunc, N, k, S_neg, norm_out, ...
        low_cost_pref, out_deg, cfg, iter, max_iter, phase2_accept)
    mut_rate = max(0.03, (3.0 / N) * (1 - 0.45 * iter / max_iter));
    if phase2_accept
        newPos = gentle_mutation_lowcost(newPos, N, k, S_neg, norm_out, low_cost_pref, mut_rate);
        if rand() < 0.45
            newPos = gentle_mutation_lowcost(newPos, N, k, S_neg, norm_out, low_cost_pref, mut_rate);
        end
        if rand() < 0.20
            newPos = gentle_mutation_envelope(newPos, N, k, S_neg, norm_out, low_cost_pref, mut_rate);
        end
    else
        rmut = rand();
        if rmut < 0.80
            newPos = gentle_mutation_lowcost(newPos, N, k, S_neg, norm_out, low_cost_pref, mut_rate);
        elseif rmut < 0.95
            newPos = gentle_mutation_envelope(newPos, N, k, S_neg, norm_out, low_cost_pref, mut_rate);
        end
    end

    [newS, newPos] = decode_caware(newPos, N, k, S_neg, out_deg, cfg);
    newS = ensure_unique_seedset(newS, k, N, S_neg, out_deg);
    [f1, f2] = ObjFunc(newS);
    newCost = [-f1; f2];
    oldCost = wolf.Cost;

    accepted = false;
    if phase2_accept
        if dominates(newCost, oldCost)
            accepted = true;
        elseif dominates(oldCost, newCost)
            accepted = (rand() < 0.05);
        else
            accepted = (rand() < 0.80);
        end
    else
        accepted = dominates(newCost, oldCost) || ~dominates(oldCost, newCost);
    end

    if accepted
        wolf.Position = newPos;
        wolf.Velocity = newVel;
        wolf.SeedSet  = newS;
        wolf.Cost     = newCost;
    end

    if dominates(newCost, wolf.Pbest.Cost)
        wolf.Pbest.Position = newPos;
        wolf.Pbest.SeedSet  = newS;
        wolf.Pbest.Cost     = newCost;
    elseif ~dominates(wolf.Pbest.Cost, newCost) && rand() < 0.40
        wolf.Pbest.Position = newPos;
        wolf.Pbest.SeedSet  = newS;
        wolf.Pbest.Cost     = newCost;
    end
end

function idx_list = pick_worst_archive_refine_indices(Archive, nPick)
    costs_mat = [Archive.Cost]';
    scale = max(costs_mat, [], 1) + eps;
    scalar_fit = costs_mat(:, 1) ./ scale(1) + costs_mat(:, 2) ./ scale(2);
    [~, order] = sort(scalar_fit, 'descend');
    n = min(nPick, numel(Archive));
    idx_list = order(1:n);
end

function newSol = local_refine_objective(sol, ObjFunc, N, k, S_neg, cs, nTry, nWeak)
    newSol = sol;
    oldSeeds = sol.SeedSet(:)';
    oldCost  = sol.Cost;
    improved = false;
    [~, seed_cent_order] = sort(cs(oldSeeds), 'ascend');
    weak_seeds = oldSeeds(seed_cent_order(1:min(nWeak, numel(oldSeeds))));

    for si_idx = 1:numel(weak_seeds)
        si = find(oldSeeds == weak_seeds(si_idx), 1);
        if isempty(si), continue; end
        cand_pool = setdiff(1:N, [oldSeeds, S_neg], 'stable');
        if isempty(cand_pool), break; end
        [~, cand_ord] = sort(cs(cand_pool), 'descend');
        nTryLocal = min(nTry, numel(cand_pool));
        bestCost = oldCost;
        bestSeed = oldSeeds(si);

        for ti = 1:nTryLocal
            trial_seeds = oldSeeds;
            trial_seeds(si) = cand_pool(cand_ord(ti));
            [f1t, f2t] = ObjFunc(trial_seeds);
            trialCost = [-f1t; f2t];
            if dominates(trialCost, bestCost)
                bestCost = trialCost;
                bestSeed = cand_pool(cand_ord(ti));
                improved = true;
            elseif ~dominates(bestCost, trialCost) && ~dominates(trialCost, bestCost)
                if trialCost(1) < bestCost(1) - 1e-9
                    bestCost = trialCost;
                    bestSeed = cand_pool(cand_ord(ti));
                    improved = true;
                end
            end
        end
        if bestSeed ~= oldSeeds(si)
            oldSeeds(si) = bestSeed;
            oldCost = bestCost;
        end
    end

    if improved
        newSol.Position = seedset_to_position(oldSeeds, N, k, S_neg);
        newSol.SeedSet  = oldSeeds;
        newSol.Cost     = oldCost;
    end
end

function [seedSet, pos] = decode_caware(pos, N, k, S_neg, out_deg, cfg)
    if nargin < 5 || isempty(out_deg)
        out_deg = ones(1, N);
    end
    if nargin < 6 || isempty(cfg)
        cfg = struct('prefer_nonzero_degree', true);
    end
    out_deg = out_deg(:)';
    [~, sort_idx] = sort(pos, 'descend');
    avail = sort_idx(~ismember(sort_idx, S_neg));
    if isfield(cfg, 'prefer_nonzero_degree') && cfg.prefer_nonzero_degree
        connected = avail(out_deg(avail) > 0);
        isolates = avail(out_deg(avail) <= 0);
        avail = [connected, isolates];
    end
    if numel(avail) >= k
        seedSet = avail(1:k);
    else
        seedSet = avail;
        need = k - numel(avail);
        pool = setdiff(1:N, [seedSet, S_neg(:)'], 'stable');
        take = min(need, numel(pool));
        if take > 0
            seedSet = [seedSet, pool(1:take)];
        end
        remain = k - numel(seedSet);
        if remain > 0
            all_rest = setdiff(1:N, seedSet, 'stable');
            seedSet = [seedSet, all_rest(1:min(remain, numel(all_rest)))];
        end
    end
    seedSet = ensure_unique_seedset(seedSet, k, N, S_neg, out_deg);
    seedSet = sort(seedSet(:)', 'ascend');
    pos = zeros(1, N);
    pos(seedSet) = 0.85 + rand(1, numel(seedSet)) * 0.15;
    non_seeds = setdiff(1:N, seedSet, 'stable');
    pos(non_seeds) = rand(1, numel(non_seeds)) * 0.45;
end

function newPos = gentle_mutation_envelope(pos, N, k, S_neg, norm_out, low_cost_pref, mut_rate)
    % 随机单点替换：优先试低 g2 候选，接受规则在 evaluate 阶段由支配关系过滤
    newPos = pos;
    [~, sort_idx] = sort(newPos, 'descend');
    avail = sort_idx(~ismember(sort_idx, S_neg));
    if numel(avail) < k, return; end
    seedIdx = avail(1:k);
    nonSeedIdx = setdiff(1:N, [seedIdx, S_neg(:)'], 'stable');
    if isempty(nonSeedIdx), return; end

    seed_out = norm_out(seedIdx);
    seed_out(seed_out < 0) = 0;
    if sum(seed_out) > 0
        prob_out = seed_out / (sum(seed_out) + eps);
        outNode = seedIdx(roulette_select(prob_out));
    else
        outNode = seedIdx(randi(numel(seedIdx)));
    end
    pref = low_cost_pref(nonSeedIdx);
    pref(pref < 0) = 0;
    if sum(pref) > 0
        prob_in = pref / (sum(pref) + eps);
        inNode = nonSeedIdx(roulette_select(prob_in));
    else
        inNode = nonSeedIdx(randi(numel(nonSeedIdx)));
    end
    newPos(outNode) = rand() * 0.15;
    newPos(inNode) = 0.85 + rand() * 0.15;
end

function idx_list = pick_envelope_refine_indices(Archive, nPick)
    costs = [Archive.Cost]';
    g1s = costs(:, 1);
    g2s = costs(:, 2);
    g2_scale = max(g2s) - min(g2s) + eps;
    g1_scale = max(g1s) - min(g1s) + eps;
    score = g1s / g1_scale + g2s / g2_scale;
    [~, order] = sort(score, 'descend');
    n = min(nPick, numel(Archive));
    idx_list = order(1:n);
end

function newSol = local_refine_envelope(sol, ObjFunc, N, k, S_neg, out_deg, nTry)
    newSol = sol;
    oldSeeds = sol.SeedSet(:)';
    oldCost = sol.Cost;
    improved = false;

    [~, repl_order] = sort(out_deg(oldSeeds), 'descend');
    cand_pool = setdiff(1:N, [oldSeeds, S_neg], 'stable');
    if isempty(cand_pool), return; end
    [~, cheap_ord] = sort(out_deg(cand_pool), 'ascend');
    [~, rich_ord] = sort(out_deg(cand_pool), 'descend');

    for ri = 1:min(5, numel(repl_order))
        si = repl_order(ri);
        bestCost = oldCost;
        bestSeed = oldSeeds(si);
        try_orders = {cheap_ord, rich_ord};
        for oi = 1:2
            ord = try_orders{oi};
            nTryLocal = min(nTry, numel(cand_pool));
            for ti = 1:nTryLocal
                trial_seeds = oldSeeds;
                trial_seeds(si) = cand_pool(ord(ti));
                [f1t, f2t] = ObjFunc(trial_seeds);
                trialCost = [-f1t; f2t];
                if accept_envelope_move(bestCost, trialCost)
                    bestCost = trialCost;
                    bestSeed = cand_pool(ord(ti));
                    improved = true;
                end
            end
        end
        if bestSeed ~= oldSeeds(si)
            oldSeeds(si) = bestSeed;
            oldCost = bestCost;
        end
    end

    if improved
        newSol.Position = seedset_to_position(oldSeeds, N, k, S_neg);
        newSol.SeedSet = oldSeeds;
        newSol.Cost = oldCost;
    end
end

function ok = accept_envelope_move(oldCost, newCost)
    if dominates(newCost, oldCost)
        ok = true;
        return;
    end
    if dominates(oldCost, newCost)
        ok = false;
        return;
    end
    if newCost(1) < oldCost(1) - 1e-9 && newCost(2) <= oldCost(2) + 1.0
        ok = true;
        return;
    end
    if newCost(2) < oldCost(2) - 1e-9 && newCost(1) <= oldCost(1) + 1.5
        ok = true;
        return;
    end
    ok = false;
end

function Archive = polish_pareto_envelope(Archive, ObjFunc, N, k, S_neg, out_deg, nTry)
    if isempty(Archive), return; end
    costs = [Archive.Cost]';
    [~, order] = sortrows(costs, [2, 1]);
    for ii = 1:numel(order)
        sol = Archive(order(ii));
        newSol = local_refine_envelope(sol, ObjFunc, N, k, S_neg, out_deg, nTry);
        if ~isequal(newSol.Cost, sol.Cost) || ~isequal(newSol.SeedSet, sol.SeedSet)
            Archive(order(ii)) = newSol;
        end
    end
end

function newPos = gentle_mutation(pos, N, k, S_neg, norm_cent, mut_rate)
    newPos = pos;
    [~, sort_idx] = sort(newPos, 'descend');
    avail = sort_idx(~ismember(sort_idx, S_neg));
    if numel(avail) < k, return; end
    seedIdx = avail(1:k);
    nonSeedIdx = setdiff(1:N, [seedIdx, S_neg(:)'], 'stable');
    if isempty(nonSeedIdx), return; end
    nSwap = 1 + (rand() < mut_rate * N * 0.45);
    for t = 1:nSwap
        if isempty(nonSeedIdx), break; end
        seed_cent = norm_cent(seedIdx);
        seed_cent(seed_cent < 0) = 0;
        if sum(seed_cent) > 0
            prob_out = 1 - seed_cent / (sum(seed_cent) + eps);
            prob_out = prob_out / sum(prob_out);
            outNode = seedIdx(roulette_select(prob_out));
        else
            outNode = seedIdx(randi(numel(seedIdx)));
        end
        non_cent = norm_cent(nonSeedIdx);
        non_cent(non_cent < 0) = 0;
        if sum(non_cent) > 0
            prob_in = non_cent / (sum(non_cent) + eps);
            inNode = nonSeedIdx(roulette_select(prob_in));
        else
            inNode = nonSeedIdx(randi(numel(nonSeedIdx)));
        end
        newPos(outNode) = rand() * 0.2;
        newPos(inNode) = 0.8 + rand() * 0.2;
        seedIdx(seedIdx == outNode) = inNode;
        nonSeedIdx(nonSeedIdx == inNode) = outNode;
    end
end

function idx = roulette_select(prob)
    csum = cumsum(prob);
    r = rand() * csum(end);
    idx = find(csum >= r, 1, 'first');
    if isempty(idx), idx = numel(prob); end
end

function P = seedset_to_position(S, N, k, S_neg)
    P = rand(1, N) * 0.45;
    Su = unique(S(:)', 'stable');
    Su = setdiff(Su, S_neg(:)', 'stable');
    Su = Su(1:min(k, numel(Su)));
    P(Su) = 0.92 + rand(1, numel(Su)) * 0.08;
end

function p = to_archive_particle(seedSet, cost, N, k, S_neg, out_deg)
    if nargin < 6 || isempty(out_deg)
        out_deg = ones(1, N);
    end
    p = struct('Position', [], 'SeedSet', [], 'Cost', []);
    p.SeedSet = ensure_unique_seedset(seedSet, k, N, S_neg, out_deg);
    c = cost(:);
    p.Cost = c(1:min(2, numel(c)));
    p.Position = seedset_to_position(p.SeedSet, N, k, S_neg);
end

function dom = dominates(x, y)
    dom = all(x <= y) && any(x < y);
end

function arch = remove_from_archive(arch, particle)
    for i = 1:numel(arch)
        if isequal(arch(i).Position, particle.Position)
            arch(i) = [];
            return;
        end
    end
end

function leader = pick_low_g2_leader(Archive, g2_cap)
    costs = [Archive.Cost]';
    g1s = costs(:, 1);
    g2s = costs(:, 2);
    idx = find(g2s <= g2_cap + 1e-9);
    if isempty(idx)
        [~, ii] = min(g2s);
        leader = Archive(ii);
        return;
    end
    [~, j] = min(g1s(idx));
    leader = Archive(idx(j));
end

function idx_list = pick_low_cost_refine_indices(Archive, nPick, g2_cap)
    % Mix envelope elites (best g1 in g2 bins) with weak band members for diversity.
    costs = [Archive.Cost]';
    idx = find(costs(:, 2) <= g2_cap + 1e-9);
    if isempty(idx)
        [~, order] = sort(costs(:, 2), 'ascend');
        idx = order(1:min(nPick, numel(order)));
        idx_list = idx(:)';
        return;
    end

    n = min(nPick, numel(idx));
    n_elite = max(1, ceil(n * 0.55));
    n_weak = n - n_elite;

    g2_sub = costs(idx, 2);
    g1_sub = costs(idx, 1);
    edges = unique([min(g2_sub), linspace(min(g2_sub), max(g2_sub), max(3, n_elite + 1)), max(g2_sub)]);
    elite = [];
    for bi = 1:(numel(edges) - 1)
        in_bin = find(g2_sub >= edges(bi) - 1e-9 & g2_sub <= edges(bi + 1) + 1e-9);
        if isempty(in_bin), continue; end
        [~, j] = min(g1_sub(in_bin));
        elite(end + 1) = idx(in_bin(j)); %#ok<AGROW>
        if numel(elite) >= n_elite, break; end
    end
    elite = unique(elite, 'stable');

    [~, weak_ord] = sort(g1_sub, 'descend');
    weak = idx(weak_ord);
    weak = weak(~ismember(weak, elite));

    idx_list = [elite(:); weak(1:min(n_weak, numel(weak)))];
    if numel(idx_list) < n
        rest = idx(~ismember(idx, idx_list));
        idx_list = [idx_list; rest(1:min(n - numel(idx_list), numel(rest)))];
    end
    idx_list = idx_list(1:min(n, numel(idx_list)));
end

function newSol = local_refine_low_cost(sol, ObjFunc, N, k, S_neg, out_deg, nTry, lock_g2)
    if nargin < 8 || isempty(lock_g2)
        lock_g2 = false;
    end
    newSol = sol;
    oldSeeds = ensure_unique_seedset(sol.SeedSet, k, N, S_neg, out_deg);
    [f1_0, f2_0] = ObjFunc(oldSeeds);
    oldCost = [-f1_0; f2_0];
    orig_bin = round(oldCost(2));
    improved = false;

    [~, repl_order] = sort(out_deg(oldSeeds), 'descend');
    nReplace = min(5, numel(oldSeeds));

    for ri = 1:nReplace
        si = repl_order(ri);
        cand_pool = setdiff(1:N, [oldSeeds, S_neg], 'stable');
        if isempty(cand_pool), break; end
        connected = cand_pool(out_deg(cand_pool) > 0);
        if ~isempty(connected)
            [~, cord] = sort(out_deg(connected), 'ascend');
            isolates = setdiff(cand_pool, connected, 'stable');
            cand_pool = [connected(cord), isolates];
        else
            [~, cand_ord] = sort(out_deg(cand_pool), 'ascend');
            cand_pool = cand_pool(cand_ord);
        end
        nTryLocal = min(nTry, numel(cand_pool));
        bestCost = oldCost;
        bestSeeds = oldSeeds;
        for ti = 1:nTryLocal
            trial_seeds = oldSeeds;
            trial_seeds(si) = cand_pool(ti);
            trial_seeds = ensure_unique_seedset(trial_seeds, k, N, S_neg, out_deg);
            [f1t, f2t] = ObjFunc(trial_seeds);
            trialCost = [-f1t; f2t];
            if lock_g2 && round(trialCost(2)) ~= orig_bin
                continue;
            end
            if accept_low_cost_move(bestCost, trialCost)
                bestCost = trialCost;
                bestSeeds = trial_seeds;
                improved = true;
            end
        end
        oldSeeds = bestSeeds;
        oldCost = bestCost;
    end

    if improved
        newSol.Position = seedset_to_position(oldSeeds, N, k, S_neg);
        newSol.SeedSet = oldSeeds;
        newSol.Cost = oldCost;
    end
end

function ok = accept_low_cost_move(oldCost, newCost)
    if dominates(newCost, oldCost)
        ok = true;
        return;
    end
    if dominates(oldCost, newCost)
        ok = false;
        return;
    end
    % Prefer leftward moves (lower g2) even with mild influence loss → bends envelope
    dg2 = oldCost(2) - newCost(2);
    dg1 = newCost(1) - oldCost(1);  % positive => worse influence
    if dg2 > 1e-9 && dg1 <= 3.5
        ok = true;
        return;
    end
    if dg2 >= 10.0 && dg1 <= 6.0
        ok = true;
        return;
    end
    if newCost(1) < oldCost(1) - 1e-9 && newCost(2) <= oldCost(2) + 10.0
        ok = true;
        return;
    end
    if newCost(2) <= oldCost(2) + 2.0 && newCost(1) < oldCost(1) - 0.2
        ok = true;
        return;
    end
    ok = false;
end

function Archive = polish_low_cost_front(Archive, ObjFunc, N, k, S_neg, out_deg, g2_cap, nTry)
    Archive = polish_low_cost_selected(Archive, ObjFunc, N, k, S_neg, out_deg, g2_cap, numel(Archive), nTry);
end

function Archive = polish_low_cost_selected(Archive, ObjFunc, N, k, S_neg, out_deg, g2_cap, nPick, nTry, lock_g2)
    if nargin < 10 || isempty(lock_g2)
        lock_g2 = false;
    end
    if isempty(Archive), return; end
    idx_list = pick_low_cost_refine_indices(Archive, nPick, g2_cap);
    for ii = 1:numel(idx_list)
        sol = Archive(idx_list(ii));
        newSol = local_refine_low_cost(sol, ObjFunc, N, k, S_neg, out_deg, nTry, lock_g2);
        if ~isequal(newSol.Cost, sol.Cost) || ~isequal(newSol.SeedSet, sol.SeedSet)
            Archive(idx_list(ii)) = newSol;
        end
    end
end

function Archive = polish_sigma_under_caps(Archive, ObjFunc, N, k, S_neg, out_deg, g2_caps, nTry)
    % Tiny-sparse: raise influence under each adaptive cost cap (compete with MOGWO/MOPSO).
    if isempty(Archive) || isempty(g2_caps), return; end
    new_particles = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    caps = unique(g2_caps(:)', 'stable');
    for ci = 1:numel(caps)
        sol = pick_seed_for_cap(Archive, caps(ci));
        newSol = local_refine_sigma_under_cap(sol, caps(ci), ObjFunc, N, k, S_neg, out_deg, nTry);
        if ~isequal(newSol.Cost, sol.Cost) || ~isequal(newSol.SeedSet, sol.SeedSet)
            np = to_archive_particle(newSol.SeedSet, newSol.Cost, N, k, S_neg, out_deg);
            if isempty(new_particles)
                new_particles = np;
            else
                new_particles(end + 1) = np; %#ok<AGROW>
            end
        end
    end
    if ~isempty(new_particles)
        Archive = UpdateArchive(Archive, new_particles, 1e6);
    end
end

function Archive = force_fill_exact_g2(Archive, ObjFunc, N, k, S_neg, out_deg, targets, nTry, cfg)
    % Force at least one archive point at each exact integer g2.
    if nargin < 9 || isempty(cfg)
        cfg = struct();
    end
    if ~isfield(cfg, 'n_try_missing_bin'), cfg.n_try_missing_bin = 0; end
    if ~isfield(cfg, 'allow_isolate_g2'), cfg.allow_isolate_g2 = []; end
    if ~isfield(cfg, 'frozen_bins'), cfg.frozen_bins = []; end
    if isempty(Archive) || isempty(targets), return; end
    targets = targets(:)';
    new_particles = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    costs = [Archive.Cost]';
    g2s = costs(:, 2);
    for ti = 1:numel(targets)
        tgt = targets(ti);
        have = any(abs(g2s - tgt) <= 1e-9);
        nTryLocal = nTry;
        if ~have
            nTryLocal = nTry + max(0, cfg.n_try_missing_bin);
        end
        isolate_ok = (tgt <= 1);
        if ~isempty(cfg.allow_isolate_g2) && tgt <= cfg.allow_isolate_g2 + 1e-12
            isolate_ok = true;
        end
        is_frozen = ~isempty(cfg.frozen_bins) && any(abs(cfg.frozen_bins(:)' - tgt) <= 1e-9);
        if is_frozen && ~have
            newSol = fill_frozen_target(Archive, tgt, ObjFunc, N, k, S_neg, out_deg, nTryLocal, cfg);
        else
            sol = pick_start_avoid_frozen(Archive, costs, tgt, cfg);
            if isolate_ok && tgt <= 1
                sol = bootstrap_low_g2_seed(sol, tgt, ObjFunc, N, k, S_neg, out_deg);
            end
            if tgt <= 1e-12
                sol = bootstrap_g2_zero(sol, ObjFunc, N, k, S_neg, out_deg);
            end
            do_pair = allow_pair_swap_for_bin(tgt, cfg);
            newSol = local_refine_to_exact_g2(sol, tgt, ObjFunc, N, k, S_neg, out_deg, nTryLocal, do_pair);
            if abs(newSol.Cost(2) - tgt) > 1e-9 && ~have
                sol2 = bootstrap_g2_zero(sol, ObjFunc, N, k, S_neg, out_deg);
                newSol = local_refine_to_exact_g2(sol2, tgt, ObjFunc, N, k, S_neg, out_deg, nTryLocal, do_pair);
            end
            if abs(newSol.Cost(2) - tgt) > 1e-9 && ~have
                pack = sample_degree_sum_pack(N, k, S_neg, out_deg, tgt);
                if ~isempty(pack)
                    sol3 = sol;
                    sol3.SeedSet = pack;
                    [f1p, f2p] = ObjFunc(pack);
                    sol3.Cost = [-f1p; f2p];
                    newSol = local_refine_to_exact_g2(sol3, tgt, ObjFunc, N, k, S_neg, out_deg, nTryLocal, do_pair);
                end
            end
        end
        if abs(newSol.Cost(2) - tgt) <= 1e-9
            np = to_archive_particle(newSol.SeedSet, newSol.Cost, N, k, S_neg, out_deg);
            if isempty(new_particles)
                new_particles = np;
            else
                new_particles(end + 1) = np; %#ok<AGROW>
            end
        end
    end
    if ~isempty(new_particles)
        snap = [snapshot_integer_bin_reps(Archive, cfg), ...
                snapshot_integer_bin_reps(new_particles, cfg)];
        Archive = UpdateArchive(Archive, new_particles, 1e6);
        Archive = protect_locked_g2_bins(Archive, snap, cfg);
    end
end

function Archive = beat_integer_g2_bins(Archive, ObjFunc, N, k, S_neg, out_deg, targets, nTry, cfg)
    % Final pass: maximize σ at every integer bin. Missing bins are force-filled.
    if nargin < 9 || isempty(cfg)
        cfg = struct();
    end
    if ~isfield(cfg, 'beat_focus_bins'), cfg.beat_focus_bins = []; end
    if ~isfield(cfg, 'n_try_focus_bin'), cfg.n_try_focus_bin = 0; end
    if isempty(Archive) || isempty(targets), return; end
    targets = targets(:)';
    new_particles = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    for ti = 1:numel(targets)
        tgt = targets(ti);
        costs = [Archive.Cost]';
        idx = find(abs(costs(:, 2) - tgt) <= 1e-9);
        if isempty(idx)
            Archive = force_fill_exact_g2(Archive, ObjFunc, N, k, S_neg, out_deg, tgt, nTry, cfg);
            costs = [Archive.Cost]';
            idx = find(abs(costs(:, 2) - tgt) <= 1e-9);
            if isempty(idx)
                continue;
            end
        end
        [~, j] = min(costs(idx, 1));
        sol = Archive(idx(j));
        nTryBin = nTry;
        is_focus = ~isempty(cfg.beat_focus_bins) && any(abs(cfg.beat_focus_bins(:)' - tgt) <= 1e-9);
        if is_focus
            nTryBin = nTry + max(0, cfg.n_try_focus_bin);
        end
        do_pair = allow_pair_swap_for_bin(tgt, cfg);
        newSol = local_refine_to_exact_g2(sol, tgt, ObjFunc, N, k, S_neg, out_deg, nTryBin, do_pair);
        if abs(newSol.Cost(2) - tgt) <= 1e-9
            np = to_archive_particle(newSol.SeedSet, newSol.Cost, N, k, S_neg, out_deg);
            if isempty(new_particles)
                new_particles = np;
            else
                new_particles(end + 1) = np; %#ok<AGROW>
            end
        end
        n_start = 0;
        if is_focus && isfield(cfg, 'n_start_focus')
            n_start = max(0, cfg.n_start_focus);
        end
        for si = 1:n_start
            pack = sample_degree_sum_pack(N, k, S_neg, out_deg, tgt);
            if isempty(pack), continue; end
            sol_s = sol;
            sol_s.SeedSet = pack;
            [f1s, f2s] = ObjFunc(pack);
            sol_s.Cost = [-f1s; f2s];
            newS = local_refine_to_exact_g2(sol_s, tgt, ObjFunc, N, k, S_neg, out_deg, nTryBin, do_pair);
            if abs(newS.Cost(2) - tgt) <= 1e-9
                np = to_archive_particle(newS.SeedSet, newS.Cost, N, k, S_neg, out_deg);
                if isempty(new_particles)
                    new_particles = np;
                else
                    new_particles(end + 1) = np; %#ok<AGROW>
                end
            end
        end
    end
    if ~isempty(new_particles)
        snap = [snapshot_integer_bin_reps(Archive, cfg), ...
                snapshot_integer_bin_reps(new_particles, cfg)];
        Archive = UpdateArchive(Archive, new_particles, 1e6);
        Archive = protect_locked_g2_bins(Archive, snap, cfg);
    end
end

function sol = bootstrap_g2_zero(sol, ObjFunc, N, k, S_neg, out_deg)
    % Pack isolates first so g2=0 is reachable on tiny sparse nets.
    pool = setdiff(1:N, S_neg(:)', 'stable');
    isolates = pool(out_deg(pool) <= 0);
    rest = setdiff(pool, isolates, 'stable');
    [~, ord] = sort(out_deg(rest), 'ascend');
    pack = [isolates, rest(ord)];
    S = pack(1:min(k, numel(pack)));
    S = repair_unique_prefer(S, k, N, S_neg, out_deg, true);
    [f1, f2] = ObjFunc(S);
    sol.SeedSet = S;
    sol.Cost = [-f1; f2];
    sol.Position = seedset_to_position(S, N, k, S_neg);
end

function sol = bootstrap_low_g2_seed(sol, ~, ObjFunc, N, k, S_neg, out_deg)
    % Build a cheap unique seed set (allow isolates for g2→0/1).
    pool = setdiff(1:N, S_neg(:)', 'stable');
    [~, ord] = sort(out_deg(pool), 'ascend');
    pool = pool(ord);
    S = pool(1:min(k, numel(pool)));
    S = repair_unique_prefer(S, k, N, S_neg, out_deg, true);
    [f1, f2] = ObjFunc(S);
    sol.SeedSet = S;
    sol.Cost = [-f1; f2];
    sol.Position = seedset_to_position(S, N, k, S_neg);
end

function S = repair_unique_prefer(S, k, N, S_neg, out_deg, prefer_low)
    S_neg = unique(S_neg(:)', 'stable');
    S = unique(S(:)', 'stable');
    S = setdiff(S, S_neg, 'stable');
    pool = setdiff(1:N, [S, S_neg], 'stable');
    if ~isempty(pool)
        if prefer_low
            [~, ord] = sort(out_deg(pool), 'ascend');
        else
            [~, ord] = sort(out_deg(pool), 'descend');
        end
        pool = pool(ord);
    end
    while numel(S) < k && ~isempty(pool)
        S(end + 1) = pool(1); %#ok<AGROW>
        pool(1) = [];
    end
    if numel(S) > k
        if prefer_low
            [~, ord] = sort(out_deg(S), 'ascend');
        else
            [~, ord] = sort(out_deg(S), 'descend');
        end
        S = S(ord(1:k));
    end
    S = S(1:min(k, numel(S)));
    S = S(:)';
end

function newSol = local_refine_to_exact_g2(sol, target_g2, ObjFunc, N, k, S_neg, out_deg, nTry, enable_pair)
    if nargin < 9 || isempty(enable_pair)
        enable_pair = false;
    end
    newSol = sol;
    prefer_low = (target_g2 <= 2);
    tiny = (target_g2 <= 12 + 1e-9);  % Oryctolagus integer bins: allow isolates
    bestSeeds = repair_unique_prefer(sol.SeedSet, k, N, S_neg, out_deg, prefer_low);
    [f1_0, f2_0] = ObjFunc(bestSeeds);
    bestCost = [-f1_0; f2_0];
    curSeeds = bestSeeds;
    curCost = bestCost;

    % Candidate universe: ultra-low g2 and tiny-sparse bins include isolates
    if prefer_low || tiny
        universe = setdiff(1:N, S_neg(:)', 'stable');
    else
        universe = find(out_deg(:)' > 0);
        universe = setdiff(universe, S_neg(:)', 'stable');
        if isempty(universe)
            universe = setdiff(1:N, S_neg(:)', 'stable');
        end
    end

    % Phase A: walk cost toward exact target_g2
    for step = 1:(3 * nTry)
        if abs(curCost(2) - target_g2) <= 1e-9
            break;
        end
        need_up = curCost(2) < target_g2 - 1e-9;
        cand_pool = setdiff(universe, curSeeds, 'stable');
        if isempty(cand_pool), break; end
        if need_up
            [~, repl_ord] = sort(out_deg(curSeeds), 'ascend');
            [~, cand_ord] = sort(out_deg(cand_pool), 'descend');
        else
            [~, repl_ord] = sort(out_deg(curSeeds), 'descend');
            [~, cand_ord] = sort(out_deg(cand_pool), 'ascend');
        end
        moved = false;
        for ri = 1:min(6, numel(repl_ord))
            si = repl_ord(ri);
            for ci = 1:min(nTry, numel(cand_ord))
                trial = curSeeds;
                trial(si) = cand_pool(cand_ord(ci));
                trial = repair_unique_prefer(trial, k, N, S_neg, out_deg, prefer_low || ~need_up);
                [f1t, f2t] = ObjFunc(trial);
                if need_up
                    closer = (f2t > curCost(2) + 1e-9) && (f2t <= target_g2 + 1e-9);
                    ok_overshoot = (f2t > curCost(2) + 1e-9) && (f2t <= target_g2 + 2);
                else
                    closer = (f2t < curCost(2) - 1e-9) && (f2t >= target_g2 - 1e-9);
                    ok_overshoot = (f2t < curCost(2) - 1e-9) && (f2t >= max(0, target_g2 - 2));
                end
                if closer || ok_overshoot
                    curSeeds = trial;
                    curCost = [-f1t; f2t];
                    moved = true;
                    break;
                end
            end
            if moved, break; end
        end
        if ~moved, break; end
    end

    if abs(curCost(2) - target_g2) > 1e-9
        return;
    end
    bestSeeds = curSeeds;
    bestCost = curCost;

    % Phase B: maximize sigma at exact g2 (same-degree / ±1 swaps)
    cand_pool = setdiff(universe, bestSeeds, 'stable');
    [~, weak_ord] = sort(out_deg(bestSeeds), 'ascend');
    nSlot = numel(weak_ord);
    if tiny
        nSlot = numel(weak_ord);  % all k slots on tiny nets
    else
        nSlot = min(6, numel(weak_ord));
    end
    for ri = 1:nSlot
        si = weak_ord(ri);
        d_old = out_deg(bestSeeds(si));
        same_deg = cand_pool(out_deg(cand_pool) == d_old);
        near_deg = cand_pool(abs(out_deg(cand_pool) - d_old) <= 1);
        try_cands = unique([same_deg, near_deg], 'stable');
        if numel(try_cands) > 1
            try_cands = try_cands(randperm(numel(try_cands)));
        end
        try_cands = try_cands(1:min(nTry, numel(try_cands)));
        for ti = 1:numel(try_cands)
            trial = bestSeeds;
            trial(si) = try_cands(ti);
            if tiny
                trial = unique(trial(:)', 'stable');
                if numel(trial) ~= k
                    continue;
                end
            else
                trial = repair_unique_prefer(trial, k, N, S_neg, out_deg, prefer_low);
            end
            [f1t, f2t] = ObjFunc(trial);
            if abs(f2t - target_g2) > 1e-9, continue; end
            trialCost = [-f1t; f2t];
            if trialCost(1) < bestCost(1) - 1e-12
                bestCost = trialCost;
                bestSeeds = trial;
                cand_pool = setdiff(universe, bestSeeds, 'stable');
            end
        end
    end

    % Phase C: degree-sum 2-swaps (focus bins only; never on frozen 0/10)
    if tiny && enable_pair && numel(bestSeeds) >= 2
        for t = 1:max(nTry, 12)
            ij = randperm(numel(bestSeeds), 2);
            need = out_deg(bestSeeds(ij(1))) + out_deg(bestSeeds(ij(2)));
            pool = setdiff(universe, bestSeeds, 'stable');
            if numel(pool) < 2
                break;
            end
            a = pool(randi(numel(pool)));
            need_b = need - out_deg(a);
            bs = pool((pool ~= a) & (abs(out_deg(pool) - need_b) < 1e-9));
            if isempty(bs)
                continue;
            end
            b = bs(randi(numel(bs)));
            trial = bestSeeds;
            trial(ij(1)) = a;
            trial(ij(2)) = b;
            trial = unique(trial(:)', 'stable');
            if numel(trial) ~= k
                continue;
            end
            [f1t, f2t] = ObjFunc(trial);
            if abs(f2t - target_g2) > 1e-9
                continue;
            end
            if -f1t < bestCost(1) - 1e-12
                bestCost = [-f1t; f2t];
                bestSeeds = trial;
            end
        end
    end

    newSol.Position = seedset_to_position(bestSeeds, N, k, S_neg);
    newSol.SeedSet = bestSeeds;
    newSol.Cost = bestCost;
end

function newSol = local_refine_sigma_under_cap(sol, g2_cap, ObjFunc, N, k, S_neg, out_deg, nTry)
    newSol = sol;
    bestSeeds = ensure_unique_seedset(sol.SeedSet, k, N, S_neg, out_deg);
    [f1_0, f2_0] = ObjFunc(bestSeeds);
    bestCost = [-f1_0; f2_0];
    improved = false;

    % Prefer connected mid-degree candidates (not isolates, not only hubs)
    cand_all = setdiff(1:N, [bestSeeds, S_neg], 'stable');
    if isempty(cand_all), return; end
    connected = cand_all(out_deg(cand_all) > 0);
    if isempty(connected)
        connected = cand_all;
    end
    d = out_deg(connected);
    [~, ord] = sort(abs(d - median(d)), 'ascend');
    try_cands = connected(ord(1:min(max(nTry, 12), numel(ord))));

    [~, weak_ord] = sort(out_deg(bestSeeds), 'ascend');  % replace weak first
    for ri = 1:min(4, numel(weak_ord))
        si = weak_ord(ri);
        for ti = 1:numel(try_cands)
            trial_seeds = bestSeeds;
            trial_seeds(si) = try_cands(ti);
            trial_seeds = ensure_unique_seedset(trial_seeds, k, N, S_neg, out_deg);
            [f1t, f2t] = ObjFunc(trial_seeds);
            trialCost = [-f1t; f2t];
            if trialCost(2) > g2_cap + 1e-9
                continue;
            end
            if trialCost(1) < bestCost(1) - 1e-9 || ...
                    (abs(trialCost(1) - bestCost(1)) <= 1e-9 && trialCost(2) < bestCost(2) - 1e-9)
                bestCost = trialCost;
                bestSeeds = trial_seeds;
                improved = true;
            end
        end
    end

    if improved
        newSol.Position = seedset_to_position(bestSeeds, N, k, S_neg);
        newSol.SeedSet = bestSeeds;
        newSol.Cost = bestCost;
    end
end

function wolves = inject_wolves_from_lowcost_archive(wolves, Archive, ObjFunc, N, k, S_neg, out_deg, cfg, nInject, g2_cap)
    costs = [Archive.Cost]';
    idx = find(costs(:, 2) <= g2_cap + 1e-9);
    if isempty(idx), return; end
    [~, ord] = sort(costs(idx, 1), 'ascend');
    ranked = idx(ord);
    nRepl = min(nInject, numel(wolves));

    for ii = 1:nRepl
        src = Archive(ranked(mod(ii - 1, numel(ranked)) + 1));
        wi = numel(wolves) - ii + 1;
        pos = src.Position + randn(1, N) * 0.025;
        pos = max(0, min(1, pos));
        [S, pos] = decode_caware(pos, N, k, S_neg, out_deg, cfg);
        S = ensure_unique_seedset(S, k, N, S_neg, out_deg);
        [f1, f2] = ObjFunc(S);
        wolves(wi).Position = pos;
        wolves(wi).Velocity = (rand(1, N) - 0.5) * 0.06;
        wolves(wi).SeedSet = S;
        wolves(wi).Cost = [-f1; f2];
        wolves(wi).Pbest.Position = pos;
        wolves(wi).Pbest.SeedSet = S;
        wolves(wi).Pbest.Cost = wolves(wi).Cost;
    end
end

function newPos = gentle_mutation_lowcost(pos, N, k, S_neg, norm_out, low_cost_pref, mut_rate)
    newPos = pos;
    [~, sort_idx] = sort(newPos, 'descend');
    avail = sort_idx(~ismember(sort_idx, S_neg));
    if numel(avail) < k, return; end
    seedIdx = avail(1:k);
    nonSeedIdx = setdiff(1:N, [seedIdx, S_neg(:)'], 'stable');
    if isempty(nonSeedIdx), return; end

    nSwap = 1 + (rand() < mut_rate * N * 0.55);
    for t = 1:nSwap
        if isempty(nonSeedIdx), break; end
        seed_out = norm_out(seedIdx);
        seed_out(seed_out < 0) = 0;
        if sum(seed_out) > 0
            prob_out = seed_out / (sum(seed_out) + eps);
            outNode = seedIdx(roulette_select(prob_out));
        else
            outNode = seedIdx(randi(numel(seedIdx)));
        end
        pref = low_cost_pref(nonSeedIdx);
        pref(pref < 0) = 0;
        if sum(pref) > 0
            prob_in = pref / (sum(pref) + eps);
            inNode = nonSeedIdx(roulette_select(prob_in));
        else
            inNode = nonSeedIdx(randi(numel(nonSeedIdx)));
        end
        newPos(outNode) = rand() * 0.18;
        newPos(inNode) = 0.82 + rand() * 0.18;
        seedIdx(seedIdx == outNode) = inNode;
        nonSeedIdx(nonSeedIdx == inNode) = outNode;
    end
end

function caps = build_g2_push_caps(N, g2_max)
    g2_max = min(g2_max, max(80, round(0.12 * N)));
    lo = max(25, round(0.035 * N));
    hi = min(g2_max, max(lo + 20, round(0.095 * N)));
    caps = unique(round(linspace(lo, hi, 6)));
    caps = caps(caps > 0);
end

function caps = build_lowcost_push_caps(N)
    % Dense caps on the paper low-cost band (esp. 50–120) to bend the left envelope
    base = [40, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120];
    scale = max(40, round(0.10 * N));
    scaled = unique(round(base * scale / 120));
    caps = unique([scaled, base]);
    caps = caps(caps > 0 & caps <= max(120, round(0.12 * N)));
    caps = sort(caps);
end

function leader = pick_envelope_alpha(Archive)
    costs = [Archive.Cost]';
    g1s = costs(:, 1);
    g2s = costs(:, 2);
    med_g2 = median(g2s);
    idx = find(g2s <= med_g2 + eps);
    if isempty(idx)
        [~, ii] = min(g1s);
        leader = Archive(ii);
        return;
    end
    [~, j] = min(g1s(idx));
    leader = Archive(idx(j));
end

function Archive = push_envelope_at_caps(Archive, ObjFunc, N, k, S_neg, out_deg, g2_caps, nTry)
    if isempty(Archive) || isempty(g2_caps), return; end
    new_particles = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    for ci = 1:numel(g2_caps)
        cap = g2_caps(ci);
        sol = pick_seed_for_cap(Archive, cap);
        newSol = local_refine_at_g2_cap(sol, cap, ObjFunc, N, k, S_neg, out_deg, nTry);
        if ~isequal(newSol.Cost, sol.Cost) || ~isequal(newSol.SeedSet, sol.SeedSet)
            np = to_archive_particle(newSol.SeedSet, newSol.Cost, N, k, S_neg, out_deg);
            if isempty(new_particles)
                new_particles = np;
            else
                new_particles(end+1) = np; %#ok<AGROW>
            end
        end
    end
    if ~isempty(new_particles)
        Archive = UpdateArchive(Archive, new_particles, 1e6);
    end
end

function Archive = bend_envelope_leftward(Archive, ObjFunc, N, k, S_neg, out_deg, g2_caps, nTry)
    % Explicit leftward bend: from each adaptive cap champion, replace expensive seeds
    % with cheaper ones while tolerating mild sigma loss → denser lower-left knee.
    if isempty(Archive) || isempty(g2_caps), return; end
    new_particles = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    use_caps = unique(g2_caps(:)', 'stable');
    for ci = 1:numel(use_caps)
        sol = pick_seed_for_cap(Archive, use_caps(ci));
        newSol = local_refine_bend_left(sol, use_caps(ci), ObjFunc, N, k, S_neg, out_deg, nTry);
        if ~isequal(newSol.Cost, sol.Cost) || ~isequal(newSol.SeedSet, sol.SeedSet)
            np = to_archive_particle(newSol.SeedSet, newSol.Cost, N, k, S_neg, out_deg);
            if isempty(new_particles)
                new_particles = np;
            else
                new_particles(end+1) = np; %#ok<AGROW>
            end
        end
    end
    if ~isempty(new_particles)
        Archive = UpdateArchive(Archive, new_particles, 1e6);
    end
end

function sol = pick_seed_for_cap(Archive, g2_cap)
    costs = [Archive.Cost]';
    idx = find(costs(:, 2) <= g2_cap + 1e-9);
    if ~isempty(idx)
        [~, j] = min(costs(idx, 1));
        sol = Archive(idx(j));
        return;
    end
    [~, j] = min(costs(:, 2));
    sol = Archive(j);
end

function newSol = local_refine_at_g2_cap(sol, g2_cap, ObjFunc, N, k, S_neg, out_deg, nTry)
    newSol = sol;
    bestSeeds = ensure_unique_seedset(sol.SeedSet, k, N, S_neg, out_deg);
    [f1_0, f2_0] = ObjFunc(bestSeeds);
    bestCost = [-f1_0; f2_0];
    improved = false;

    [~, repl_order] = sort(out_deg(bestSeeds), 'descend');
    for ri = 1:min(5, numel(repl_order))
        si = repl_order(ri);
        cand_pool = setdiff(1:N, [bestSeeds, S_neg], 'stable');
        if isempty(cand_pool), break; end
        nCand = min(numel(cand_pool), max(nTry, 12));
        cheap_n = max(8, floor(nCand * 0.60));
        [~, cheap_ord] = sort(out_deg(cand_pool), 'ascend');
        nCheap = min(cheap_n, numel(cheap_ord));
        rest = cheap_ord(nCheap+1:end);
        if ~isempty(rest)
            rest = rest(randperm(numel(rest)));
        end
        mix_ord = [cheap_ord(1:nCheap), rest];
        mix_ord = mix_ord(1:min(nCand, numel(mix_ord)));
        try_cands = cand_pool(mix_ord);
        for ti = 1:numel(try_cands)
            trial_seeds = bestSeeds;
            trial_seeds(si) = try_cands(ti);
            trial_seeds = ensure_unique_seedset(trial_seeds, k, N, S_neg, out_deg);
            [f1t, f2t] = ObjFunc(trial_seeds);
            trialCost = [-f1t; f2t];
            if trialCost(2) > g2_cap + 1e-9
                continue;
            end
            if accept_cap_improvement(bestCost, trialCost, g2_cap)
                bestCost = trialCost;
                bestSeeds = trial_seeds;
                improved = true;
            end
        end
    end

    if improved
        newSol.Position = seedset_to_position(bestSeeds, N, k, S_neg);
        newSol.SeedSet = bestSeeds;
        newSol.Cost = bestCost;
    end
end

function newSol = local_refine_bend_left(sol, g2_cap, ObjFunc, N, k, S_neg, out_deg, nTry)
    % Force cost reduction under a soft influence budget to populate the knee.
    newSol = sol;
    bestSeeds = ensure_unique_seedset(sol.SeedSet, k, N, S_neg, out_deg);
    [f1_0, f2_0] = ObjFunc(bestSeeds);
    bestCost = [-f1_0; f2_0];
    improved = false;

    [~, repl_order] = sort(out_deg(bestSeeds), 'descend');
    for ri = 1:min(5, numel(repl_order))
        si = repl_order(ri);
        cand_pool = setdiff(1:N, [bestSeeds, S_neg], 'stable');
        if isempty(cand_pool), break; end
        [~, cheap_ord] = sort(out_deg(cand_pool), 'ascend');
        try_cands = cand_pool(cheap_ord(1:min(nTry, numel(cheap_ord))));
        for ti = 1:numel(try_cands)
            if out_deg(try_cands(ti)) >= out_deg(bestSeeds(si)) - 1e-9
                continue;  % only cheaper (or equal-degree) replacements
            end
            trial_seeds = bestSeeds;
            trial_seeds(si) = try_cands(ti);
            trial_seeds = ensure_unique_seedset(trial_seeds, k, N, S_neg, out_deg);
            [f1t, f2t] = ObjFunc(trial_seeds);
            trialCost = [-f1t; f2t];
            if trialCost(2) > min(g2_cap, bestCost(2)) + 1e-9
                continue;
            end
            dg2 = bestCost(2) - trialCost(2);
            dg1 = trialCost(1) - bestCost(1);
            better = dominates(trialCost, bestCost) || ...
                (dg2 > 1e-9 && dg1 <= 4.0) || ...
                (dg2 >= 8.0 && dg1 <= 7.0) || ...
                (trialCost(1) < bestCost(1) - 1e-9 && trialCost(2) <= bestCost(2) + 1e-9);
            if better
                bestCost = trialCost;
                bestSeeds = trial_seeds;
                improved = true;
            end
        end
    end

    if improved
        newSol.Position = seedset_to_position(bestSeeds, N, k, S_neg);
        newSol.SeedSet = bestSeeds;
        newSol.Cost = bestCost;
    end
end

function ok = accept_cap_improvement(bestCost, trialCost, g2_cap)
    if trialCost(2) > g2_cap + 1e-9
        ok = false;
        return;
    end
    if dominates(trialCost, bestCost)
        ok = true;
        return;
    end
    if trialCost(1) < bestCost(1) - 1e-9
        ok = true;
        return;
    end
    if trialCost(1) <= bestCost(1) + 1.0 && trialCost(2) < bestCost(2) - 1e-9
        ok = true;
        return;
    end
    if trialCost(2) <= g2_cap + 1e-9 && trialCost(1) < bestCost(1) - 0.15
        ok = true;
        return;
    end
    ok = false;
end

function wolves = inject_random_mogwo_wolves(wolves, ObjFunc, N, k, S_neg, out_deg, cfg, nInject)
    nRepl = min(nInject, numel(wolves));
    for ii = 1:nRepl
        wi = numel(wolves) - ii + 1;
        pos = rand(1, N);
        [S, pos] = decode_caware(pos, N, k, S_neg, out_deg, cfg);
        S = ensure_unique_seedset(S, k, N, S_neg, out_deg);
        [f1, f2] = ObjFunc(S);
        wolves(wi).Position = pos;
        wolves(wi).Velocity = (rand(1, N) - 0.5) * 0.08;
        wolves(wi).SeedSet = S;
        wolves(wi).Cost = [-f1; f2];
        wolves(wi).Pbest.Position = pos;
        wolves(wi).Pbest.SeedSet = S;
        wolves(wi).Pbest.Cost = wolves(wi).Cost;
    end
end

function Archive = prune_dominated_weak_lowcost(Archive, rel_sigma_floor, cfg)
    if nargin < 3 || isempty(cfg)
        cfg = struct();
    end
    if numel(Archive) < 2, return; end
    lock = isfield(cfg, 'lock_integer_bins') && cfg.lock_integer_bins;
    costs = [Archive.Cost]';
    g1s = costs(:, 1);
    g2s = costs(:, 2);
    bins = round(g2s);
    best_g1 = min(g1s);
    keep = true(numel(Archive), 1);
    for i = 1:numel(Archive)
        % Never drop g2=0 (leftmost envelope point).
        if g2s(i) <= 1e-9
            continue;
        end
        % Never drop the only representative of a locked integer bin.
        if lock && sum(bins == bins(i)) <= 1
            continue;
        end
        if g2s(i) <= 1e-9 && g1s(i) > best_g1 * rel_sigma_floor
            keep(i) = false;
        end
    end
    dup_key = round(costs * 1000) / 1000;
    [~, ia] = unique(dup_key, 'rows', 'stable');
    drop = setdiff(1:numel(keep), ia);
    for di = 1:numel(drop)
        j = drop(di);
        if g2s(j) <= 1e-9
            continue;
        end
        if lock && sum(bins == bins(j)) <= 1
            continue;
        end
        keep(j) = false;
    end
    Archive = Archive(keep);
end

function snap = snapshot_integer_bin_reps(Archive, cfg)
    snap = struct('g2', {}, 'particle', {});
    if isempty(Archive)
        return;
    end
    if ~isfield(cfg, 'lock_integer_bins') || ~cfg.lock_integer_bins
        return;
    end
    Archive = Archive(:);
    costs = [Archive.Cost]';
    if isfield(cfg, 'g2_force_fill') && ~isempty(cfg.g2_force_fill)
        lock_bins = unique(round(cfg.g2_force_fill(:)))';
    else
        lock_bins = unique(round(costs(:, 2)))';
    end
    for bi = 1:numel(lock_bins)
        b = lock_bins(bi);
        idx = find(round(costs(:, 2)) == b);
        if isempty(idx), continue; end
        [~, j] = min(costs(idx, 1));
        snap(end + 1).g2 = b; %#ok<AGROW>
        snap(end).particle = Archive(idx(j));
    end
end

function Archive = protect_locked_g2_bins(Archive, snap, cfg)
    if isempty(snap)
        return;
    end
    if ~isfield(cfg, 'lock_integer_bins') || ~cfg.lock_integer_bins
        return;
    end
    if isempty(Archive)
        Archive = normalize_archive_particles(reshape([snap.particle], [], 1));
        return;
    end
    Archive = normalize_archive_particles(Archive);
    costs = [Archive.Cost]';
    have = round(costs(:, 2));
    for i = 1:numel(snap)
        if any(have == snap(i).g2)
            continue;
        end
        np = normalize_archive_particles(snap(i).particle);
        Archive = [Archive; np]; %#ok<AGROW>
        have(end + 1, 1) = snap(i).g2; %#ok<AGROW>
    end
end

function sticky = harvest_sticky(sticky, Archive, wolves, cfg)
    if ~isfield(cfg, 'frozen_bins') || isempty(cfg.frozen_bins)
        return;
    end
    parts = [];
    if ~isempty(Archive)
        parts = normalize_archive_particles(Archive);
    end
    if nargin >= 3 && ~isempty(wolves)
        w = normalize_archive_particles(wolves);
        if isempty(parts)
            parts = w;
        else
            parts = [parts; w];
        end
    end
    if isempty(parts)
        return;
    end
    costs = [parts.Cost]';
    for bi = 1:numel(cfg.frozen_bins)
        b = cfg.frozen_bins(bi);
        idx = find(abs(costs(:, 2) - b) <= 1e-9);
        if isempty(idx)
            continue;
        end
        [~, j] = min(costs(idx, 1));
        p = parts(idx(j));
        hit = [];
        for si = 1:numel(sticky)
            if sticky(si).g2 == b
                hit = si;
                break;
            end
        end
        if isempty(hit)
            sticky(end + 1).g2 = b; %#ok<AGROW>
            sticky(end).particle = p;
        elseif p.Cost(1) < sticky(hit).particle.Cost(1) - 1e-12
            sticky(hit).particle = p;
        end
    end
end

function newSol = fill_frozen_target(Archive, tgt, ObjFunc, N, k, S_neg, out_deg, nTry, cfg)
    n_pack = 8;
    if isfield(cfg, 'n_pack_frozen') && cfg.n_pack_frozen > 0
        n_pack = cfg.n_pack_frozen;
    end
    newSol = struct('Position', [], 'SeedSet', [], 'Cost', [inf; inf]);
    found = false;
    for s = 1:n_pack
        pack = sample_degree_sum_pack(N, k, S_neg, out_deg, tgt);
        if isempty(pack)
            continue;
        end
        sol = struct('Position', [], 'SeedSet', pack, 'Cost', []);
        [f1, f2] = ObjFunc(pack);
        sol.Cost = [-f1; f2];
        cand = local_refine_to_exact_g2(sol, tgt, ObjFunc, N, k, S_neg, out_deg, nTry, false);
        if abs(cand.Cost(2) - tgt) <= 1e-9
            if ~found || cand.Cost(1) < newSol.Cost(1) - 1e-12
                newSol = cand;
                found = true;
            end
        end
    end
    if found
        return;
    end
    if isempty(Archive)
        return;
    end
    costs = [Archive.Cost]';
    below = find(abs(costs(:, 2) - (tgt - 1)) <= 1e-9);
    if isempty(below)
        return;
    end
    [~, j] = min(costs(below, 1));
    newSol = bump_g2_by_one(Archive(below(j)), tgt, ObjFunc, N, k, S_neg, out_deg, nTry);
end

function newSol = bump_g2_by_one(sol, target, ObjFunc, N, k, S_neg, out_deg, nTry)
    newSol = sol;
    seeds = unique(sol.SeedSet(:)', 'stable');
    if numel(seeds) ~= k
        return;
    end
    [f1, f2] = ObjFunc(seeds);
    bestCost = [-f1; f2];
    found = false;
    pool = setdiff(1:N, [seeds, S_neg(:)'], 'stable');
    if isempty(pool)
        return;
    end
    for i = 1:numel(seeds)
        d = out_deg(seeds(i));
        cands = pool(out_deg(pool) == d + 1);
        if isempty(cands)
            cands = pool(out_deg(pool) > d);
        end
        if numel(cands) > 1
            cands = cands(randperm(numel(cands)));
        end
        cands = cands(1:min(nTry, numel(cands)));
        for ci = 1:numel(cands)
            trial = seeds;
            trial(i) = cands(ci);
            trial = unique(trial(:)', 'stable');
            if numel(trial) ~= k
                continue;
            end
            [f1t, f2t] = ObjFunc(trial);
            if abs(f2t - target) > 1e-9
                continue;
            end
            trialCost = [-f1t; f2t];
            if ~found || trialCost(1) < bestCost(1) - 1e-12
                bestCost = trialCost;
                seeds = trial;
                found = true;
            end
        end
        if found
            break;
        end
    end
    if found
        newSol.SeedSet = seeds;
        newSol.Cost = bestCost;
        newSol.Position = seedset_to_position(seeds, N, k, S_neg);
    end
end

function Archive = restore_frozen_bins(Archive, sticky, ObjFunc, N, k, S_neg, out_deg, cfg)
    Archive = protect_locked_g2_bins(Archive, sticky, cfg);
    if isempty(cfg.frozen_bins)
        return;
    end
    for bi = 1:numel(cfg.frozen_bins)
        b = cfg.frozen_bins(bi);
        if isempty(Archive)
            have = false;
        else
            costs = [Archive.Cost]';
            have = any(abs(costs(:, 2) - b) <= 1e-9);
        end
        if have
            continue;
        end
        nTry = 24;
        if isfield(cfg, 'n_try_force_fill')
            nTry = max(cfg.n_try_force_fill, 24);
        end
        cand = fill_frozen_target(Archive, b, ObjFunc, N, k, S_neg, out_deg, nTry, cfg);
        if abs(cand.Cost(2) - b) <= 1e-9
            np = to_archive_particle(cand.SeedSet, cand.Cost, N, k, S_neg, out_deg);
            if isempty(Archive)
                Archive = np;
            else
                Archive = protect_locked_g2_bins([normalize_archive_particles(Archive); np], ...
                    sticky, cfg);
            end
        end
    end
end

function Archive = close_envelope_gaps(Archive, ObjFunc, N, k, S_neg, out_deg, cfg)
    % Post-search: improve remaining envelope gaps without dropping other bins.
    targets = cfg.final_gap_bins(:)';
    if isempty(Archive) || isempty(targets)
        return;
    end
    snap_all = snapshot_integer_bin_reps(Archive, cfg);
    nCap = 160;
    if isfield(cfg, 'n_gap_enum') && cfg.n_gap_enum > 0
        nCap = cfg.n_gap_enum;
    end
    new_particles = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    costs = [Archive.Cost]';
    zidx = find(abs(costs(:, 2)) <= 1e-9);
    if isempty(zidx)
        [~, iz] = min(costs(:, 2));
    else
        [~, j] = min(costs(zidx, 1));
        iz = zidx(j);
    end
    S0 = Archive(iz).SeedSet(:)';
    for ti = 1:numel(targets)
        tgt = targets(ti);
        idx_ex = find(abs(costs(:, 2) - tgt) <= 1e-9);
        n_used = 0;
        for ii = 1:numel(idx_ex)
            [nps, n_used] = enum_same_degree_swaps(Archive(idx_ex(ii)).SeedSet(:)', ...
                tgt, ObjFunc, N, k, S_neg, out_deg, nCap - n_used);
            new_particles = append_gap_particles(new_particles, nps);
        end
        if n_used < nCap
            [nps, n_lift] = enum_lift_from_zero(S0, tgt, ObjFunc, N, k, S_neg, out_deg, nCap - n_used);
            new_particles = append_gap_particles(new_particles, nps);
            n_used = n_used + n_lift; %#ok<NASGU>
        end
        below = find(abs(costs(:, 2) - (tgt - 1)) <= 1e-9);
        if ~isempty(below)
            [~, j] = min(costs(below, 1));
            bumped = bump_g2_by_one(Archive(below(j)), tgt, ObjFunc, N, k, S_neg, out_deg, 32);
            if abs(bumped.Cost(2) - tgt) <= 1e-9
                np = to_archive_particle(bumped.SeedSet, bumped.Cost, N, k, S_neg, out_deg);
                new_particles = append_gap_particles(new_particles, np);
            end
        end
    end
    if ~isempty(new_particles)
        Archive = UpdateArchive(Archive, new_particles, 1e6);
    end
    cfg_gap = cfg;
    cfg_gap.beat_focus_bins = targets;
    cfg_gap.frozen_bins = setdiff(cfg.g2_force_fill(:)', targets);
    if isfield(cfg, 'n_start_focus')
        cfg_gap.n_start_focus = max(cfg.n_start_focus, 8);
    else
        cfg_gap.n_start_focus = 8;
    end
    Archive = beat_integer_g2_bins(Archive, ObjFunc, N, k, S_neg, out_deg, ...
        targets, max(cfg.n_try_force_fill, 32), cfg_gap);
    snap_keep = snapshot_integer_bin_reps(Archive, cfg);
    costs2 = [Archive.Cost]';
    idx3 = find(abs(costs2(:, 2) - 3) <= 1e-9);
    if ~isempty(idx3)
        [~, j3] = min(costs2(idx3, 1));
        npsB = beam_isolates_at_g2(Archive(idx3(j3)).SeedSet(:)', 3, ...
            ObjFunc, N, k, S_neg, out_deg, S0);
        if ~isempty(npsB)
            Archive = UpdateArchive(Archive, npsB, 1e6);
        end
    end
    Archive = protect_locked_g2_bins(Archive, snap_keep, cfg);
    Archive = protect_locked_g2_bins(Archive, snap_all, cfg);
end

function parts = append_gap_particles(parts, nps)
    if isempty(nps)
        return;
    end
    nps = nps(:);
    if isempty(parts)
        parts = nps;
    else
        parts = [parts; nps];
    end
end

function nps = beam_isolates_at_g2(seeds, tgt, ObjFunc, N, k, S_neg, out_deg, S0)
    nps = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    seeds = unique(seeds(:)', 'stable');
    if numel(seeds) ~= k
        return;
    end
    core = seeds(out_deg(seeds) > 0);
    if isempty(core)
        return;
    end
    avail = setdiff(1:N, [S_neg(:)', core], 'stable');
    iso_all = avail(out_deg(avail) <= 0);
    dummy = S0(out_deg(S0) <= 0);
    dummy = unique([dummy, iso_all], 'stable');
    dummy = dummy(~ismember(dummy, core));
    if numel(iso_all) < 1
        return;
    end
    beam_iso = {};
    beam_sig = [];
    widths = [25, 40, 40, 40];
    for i = 1:numel(iso_all)
        trial = fill_beam_pack(core, iso_all(i), dummy, k);
        [f1, f2] = ObjFunc(trial);
        if abs(f2 - tgt) > 1e-9
            continue;
        end
        beam_iso{end + 1} = iso_all(i); %#ok<AGROW>
        beam_sig(end + 1) = f1; %#ok<AGROW>
        nps = append_gap_particles(nps, to_archive_particle(trial, [-f1; f2], N, k, S_neg, out_deg));
    end
    [beam_iso, beam_sig] = keep_beam_top(beam_iso, beam_sig, widths(1));
    for depth = 2:5
        new_iso = {};
        new_sig = [];
        for bi = 1:numel(beam_iso)
            used = beam_iso{bi};
            cands = setdiff(iso_all, used, 'stable');
            for ci = 1:numel(cands)
                pref = [used, cands(ci)];
                trial = fill_beam_pack(core, pref, dummy, k);
                [f1, f2] = ObjFunc(trial);
                if abs(f2 - tgt) > 1e-9
                    continue;
                end
                new_iso{end + 1} = pref; %#ok<AGROW>
                new_sig(end + 1) = f1; %#ok<AGROW>
                nps = append_gap_particles(nps, to_archive_particle(trial, [-f1; f2], N, k, S_neg, out_deg));
            end
        end
        w = widths(min(depth, numel(widths)));
        if depth == 5
            w = numel(new_sig);
        end
        [beam_iso, beam_sig] = keep_beam_top(new_iso, new_sig, w); %#ok<ASGLU>
    end
end

function trial = fill_beam_pack(core, pref, dummy, k)
    pref = unique(pref(:)', 'stable');
    need = k - numel(core) - numel(pref);
    pad = dummy(~ismember(dummy, [core, pref]));
    if need > 0 && ~isempty(pad)
        trial = unique([core, pref, pad(1:min(need, numel(pad)))], 'stable');
    else
        trial = unique([core, pref], 'stable');
    end
end

function [iso, sig] = keep_beam_top(iso, sig, w)
    if isempty(sig)
        iso = {};
        sig = [];
        return;
    end
    [~, ord] = sort(sig, 'descend');
    take = ord(1:min(w, numel(ord)));
    iso = iso(take);
    sig = sig(take);
end

function [nps, n_used] = enum_same_degree_swaps(seeds, tgt, ObjFunc, N, k, S_neg, out_deg, nCap)
    nps = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    n_used = 0;
    seeds = unique(seeds(:)', 'stable');
    if numel(seeds) ~= k || nCap <= 0
        return;
    end
    pool = setdiff(1:N, [seeds, S_neg(:)'], 'stable');
    if isempty(pool)
        return;
    end
    for si = 1:numel(seeds)
        d = out_deg(seeds(si));
        alts = pool(out_deg(pool) == d);
        for ai = 1:numel(alts)
            if n_used >= nCap
                return;
            end
            trial = seeds;
            trial(si) = alts(ai);
            trial = unique(trial(:)', 'stable');
            if numel(trial) ~= k
                continue;
            end
            n_used = n_used + 1;
            [f1, f2] = ObjFunc(trial);
            if abs(f2 - tgt) > 1e-9
                continue;
            end
            np = to_archive_particle(trial, [-f1; f2], N, k, S_neg, out_deg);
            nps = append_gap_particles(nps, np);
        end
    end
end

function [nps, n_used] = polish_isolate_slots(seeds, tgt, ObjFunc, N, k, S_neg, out_deg, nCap)
    nps = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    n_used = 0;
    seeds = unique(seeds(:)', 'stable');
    if numel(seeds) ~= k || nCap <= 0
        return;
    end
    [f1, f2] = ObjFunc(seeds);
    n_used = n_used + 1;
    if abs(f2 - tgt) > 1e-9
        return;
    end
    best = seeds;
    bestG1 = -f1;
    iso_idx = find(out_deg(best) <= 0);
    pool = setdiff(find(out_deg(:)' <= 0), [best, S_neg(:)'], 'stable');
    if isempty(iso_idx) || isempty(pool)
        np = to_archive_particle(best, [-bestG1; tgt], N, k, S_neg, out_deg);
        nps = append_gap_particles(nps, np);
        return;
    end
    improved = true;
    pass = 0;
    while improved && pass < 3 && n_used < nCap
        improved = false;
        pass = pass + 1;
        localSeeds = best;
        localG1 = bestG1;
        for si = 1:numel(iso_idx)
            for ai = 1:numel(pool)
                if n_used >= nCap
                    break;
                end
                trial = best;
                trial(iso_idx(si)) = pool(ai);
                trial = unique(trial(:)', 'stable');
                if numel(trial) ~= k
                    continue;
                end
                n_used = n_used + 1;
                [f1t, f2t] = ObjFunc(trial);
                if abs(f2t - tgt) > 1e-9
                    continue;
                end
                if f1t > localG1 + 1e-12
                    localG1 = f1t;
                    localSeeds = trial;
                    improved = true;
                end
            end
        end
        if improved
            best = localSeeds;
            bestG1 = localG1;
            iso_idx = find(out_deg(best) <= 0);
            pool = setdiff(find(out_deg(:)' <= 0), [best, S_neg(:)'], 'stable');
        end
    end
    np = to_archive_particle(best, [-bestG1; tgt], N, k, S_neg, out_deg);
    nps = append_gap_particles(nps, np);
end

function [nps, n_used] = random_isolate_restarts(seeds, tgt, ObjFunc, N, k, S_neg, out_deg, nRestart)
    nps = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    n_used = 0;
    seeds = unique(seeds(:)', 'stable');
    if numel(seeds) ~= k || nRestart <= 0
        return;
    end
    core = seeds(out_deg(seeds) > 0);
    n_iso = k - numel(core);
    if n_iso < 1
        return;
    end
    pool = setdiff(find(out_deg(:)' <= 0), [core, S_neg(:)'], 'stable');
    if numel(pool) < n_iso
        return;
    end
    [f1, f2] = ObjFunc(seeds);
    n_used = n_used + 1;
    best = seeds;
    bestG1 = -f1;
    if abs(f2 - tgt) > 1e-9
        bestG1 = -inf;
    end
    for r = 1:nRestart
        pick = pool(randperm(numel(pool), n_iso));
        trial = unique([core, pick], 'stable');
        if numel(trial) ~= k
            continue;
        end
        n_used = n_used + 1;
        [f1t, f2t] = ObjFunc(trial);
        if abs(f2t - tgt) > 1e-9
            continue;
        end
        np = to_archive_particle(trial, [-f1t; f2t], N, k, S_neg, out_deg);
        nps = append_gap_particles(nps, np);
        if f1t > bestG1 + 1e-12
            bestG1 = f1t;
            best = trial;
        end
    end
    if isfinite(bestG1)
        np = to_archive_particle(best, [-bestG1; tgt], N, k, S_neg, out_deg);
        nps = append_gap_particles(nps, np);
    end
end

function [nps, n_used] = isolate_pair_swaps(seeds, tgt, ObjFunc, N, k, S_neg, out_deg, nTry)
    nps = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    n_used = 0;
    seeds = unique(seeds(:)', 'stable');
    if numel(seeds) ~= k || nTry <= 0
        return;
    end
    iso_idx = find(out_deg(seeds) <= 0);
    if numel(iso_idx) < 2
        return;
    end
    pool = setdiff(find(out_deg(:)' <= 0), [seeds, S_neg(:)'], 'stable');
    if numel(pool) < 2
        return;
    end
    [f1, f2] = ObjFunc(seeds);
    n_used = n_used + 1;
    if abs(f2 - tgt) > 1e-9
        return;
    end
    best = seeds;
    bestG1 = -f1;
    for t = 1:nTry
        slots = iso_idx(randperm(numel(iso_idx), 2));
        alts = pool(randperm(numel(pool), 2));
        trial = best;
        trial(slots(1)) = alts(1);
        trial(slots(2)) = alts(2);
        trial = unique(trial(:)', 'stable');
        if numel(trial) ~= k
            continue;
        end
        n_used = n_used + 1;
        [f1t, f2t] = ObjFunc(trial);
        if abs(f2t - tgt) > 1e-9
            continue;
        end
        np = to_archive_particle(trial, [-f1t; f2t], N, k, S_neg, out_deg);
        nps = append_gap_particles(nps, np);
        if f1t > bestG1 + 1e-12
            bestG1 = f1t;
            best = trial;
            iso_idx = find(out_deg(best) <= 0);
            pool = setdiff(find(out_deg(:)' <= 0), [best, S_neg(:)'], 'stable');
            if numel(pool) < 2
                break;
            end
        end
    end
    np = to_archive_particle(best, [-bestG1; tgt], N, k, S_neg, out_deg);
    nps = append_gap_particles(nps, np);
end

function [nps, n_used] = polish_d2d1_isolate_cores(Archive, S0, tgt, ObjFunc, N, k, S_neg, out_deg, nCap)
    nps = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    n_used = 0;
    avail = setdiff(1:N, S_neg(:)', 'stable');
    iso_all = avail(out_deg(avail) <= 0);
    conn = avail(out_deg(avail) > 0);
    d1 = conn(out_deg(conn) == 1);
    d2 = conn(out_deg(conn) == 2);
    iso = S0(out_deg(S0) <= 0);
    iso = unique([iso, iso_all], 'stable');
    if numel(iso) < (k - 2)
        return;
    end
    pad = iso(1:(k - 2));
    bestSeeds = [];
    bestG1 = -inf;
    for i = 1:numel(d2)
        for j = 1:numel(d1)
            if n_used >= nCap
                break;
            end
            core = [d2(i), d1(j)];
            rest = pad(~ismember(pad, core));
            if numel(rest) < (k - 2)
                rest = iso(~ismember(iso, core));
            end
            if numel(rest) < (k - 2)
                continue;
            end
            trial = unique([core, rest(1:(k - 2))], 'stable');
            if numel(trial) ~= k
                continue;
            end
            n_used = n_used + 1;
            [f1, f2] = ObjFunc(trial);
            if abs(f2 - tgt) > 1e-9
                continue;
            end
            if f1 > bestG1 + 1e-12
                bestG1 = f1;
                bestSeeds = trial;
            end
            np = to_archive_particle(trial, [-f1; f2], N, k, S_neg, out_deg);
            nps = append_gap_particles(nps, np);
        end
    end
    if ~isempty(Archive)
        costs = [Archive.Cost]';
        idx = find(abs(costs(:, 2) - tgt) <= 1e-9);
        if ~isempty(idx)
            [~, j] = min(costs(idx, 1));
            cand = Archive(idx(j)).SeedSet(:)';
            if isempty(bestSeeds) || (-Archive(idx(j)).Cost(1) > bestG1 - 1e-12)
                bestSeeds = cand;
            end
        end
    end
    if ~isempty(bestSeeds)
        leftover = max(80, nCap - n_used);
        [nps2, n2] = polish_isolate_slots(bestSeeds, tgt, ObjFunc, N, k, S_neg, out_deg, leftover);
        n_used = n_used + n2;
        nps = append_gap_particles(nps, nps2);
    end
end

function [nps, n_used] = enum_lift_from_zero(S0, tgt, ObjFunc, N, k, S_neg, out_deg, nCap)
    nps = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    n_used = 0;
    if nCap <= 0
        return;
    end
    avail = setdiff(1:N, S_neg(:)', 'stable');
    iso_all = avail(out_deg(avail) <= 0);
    conn = avail(out_deg(avail) > 0);
    iso = S0(out_deg(S0) <= 0);
    iso = unique([iso, iso_all], 'stable');
    if numel(iso) < k
        iso = unique([iso, avail], 'stable');
    end
    iso = iso(1:min(k, numel(iso)));
    cores = {};
    if tgt <= 1 + 1e-9
        d1 = conn(out_deg(conn) == 1);
        for i = 1:numel(d1)
            cores{end + 1} = d1(i); %#ok<AGROW>
        end
    elseif tgt <= 3 + 1e-9
        d1 = conn(out_deg(conn) == 1);
        d2 = conn(out_deg(conn) == 2);
        d3 = conn(out_deg(conn) == 3);
        for i = 1:numel(d3)
            cores{end + 1} = d3(i); %#ok<AGROW>
        end
        n1 = min(12, numel(d1));
        n2 = min(12, numel(d2));
        for i = 1:n2
            for j = 1:n1
                if d1(j) ~= d2(i)
                    cores{end + 1} = [d2(i), d1(j)]; %#ok<AGROW>
                end
            end
        end
        if n1 >= 3
            comb = nchoosek(d1(1:n1), 3);
            ncomb = min(size(comb, 1), max(8, nCap));
            for i = 1:ncomb
                cores{end + 1} = comb(i, :); %#ok<AGROW>
            end
        end
    else
        for d = 1:tgt
            nodes = conn(out_deg(conn) == d);
            leftover = tgt - d;
            if leftover <= 0
                for i = 1:min(numel(nodes), nCap)
                    cores{end + 1} = nodes(i); %#ok<AGROW>
                end
            else
                mates = conn(out_deg(conn) == leftover);
                nA = min(8, numel(nodes));
                nB = min(8, numel(mates));
                for i = 1:nA
                    for j = 1:nB
                        if nodes(i) ~= mates(j)
                            cores{end + 1} = [nodes(i), mates(j)]; %#ok<AGROW>
                        end
                    end
                end
            end
        end
    end
    for ci = 1:numel(cores)
        addn = unique(cores{ci}(:)', 'stable');
        n_add = numel(addn);
        if n_add < 1 || n_add > k
            continue;
        end
        rest = iso(~ismember(iso, addn));
        if numel(rest) < (k - n_add)
            rest = unique([rest, iso_all, avail], 'stable');
            rest = rest(~ismember(rest, addn));
        end
        if numel(rest) < (k - n_add)
            continue;
        end
        n_slot = max(1, min(k - n_add + 1, 4));
        for shift = 0:(n_slot - 1)
            if n_used >= nCap
                return;
            end
            take = rest((1 + shift):min(numel(rest), k - n_add + shift));
            if numel(take) < (k - n_add)
                continue;
            end
            take = take(1:(k - n_add));
            trial = unique([addn, take], 'stable');
            if numel(trial) ~= k
                continue;
            end
            n_used = n_used + 1;
            [f1, f2] = ObjFunc(trial);
            if abs(f2 - tgt) > 1e-9
                continue;
            end
            np = to_archive_particle(trial, [-f1; f2], N, k, S_neg, out_deg);
            nps = append_gap_particles(nps, np);
        end
    end
end

function ok = allow_pair_swap_for_bin(tgt, cfg)
    frozen = [];
    if isfield(cfg, 'frozen_bins')
        frozen = cfg.frozen_bins(:)';
    end
    if ~isempty(frozen) && any(abs(frozen - tgt) <= 1e-9)
        ok = false;
        return;
    end
    focus = [];
    if isfield(cfg, 'beat_focus_bins')
        focus = cfg.beat_focus_bins(:)';
    end
    if ~isempty(focus) && any(abs(focus - tgt) <= 1e-9)
        ok = true;
        return;
    end
    ok = (tgt >= 4 - 1e-9) && (tgt <= 8 + 1e-9);
end

function sol = pick_start_avoid_frozen(Archive, costs, tgt, cfg)
    g2s = costs(:, 2);
    frozen = [];
    if isfield(cfg, 'frozen_bins')
        frozen = cfg.frozen_bins(:)';
    end
    exact = find(abs(g2s - tgt) <= 1e-9);
    if ~isempty(exact)
        [~, j] = min(costs(exact, 1));
        sol = Archive(exact(j));
        return;
    end
    bins = round(g2s);
    cand = find(g2s >= tgt - 1e-9);
    keep = [];
    for ii = 1:numel(cand)
        ai = cand(ii);
        b = bins(ai);
        if ~isempty(frozen) && any(frozen == b) && b ~= round(tgt) && sum(bins == b) <= 1
            continue;
        end
        keep(end + 1) = ai; %#ok<AGROW>
    end
    if isempty(keep)
        keep = find(~ismember(bins, frozen) | (bins == round(tgt)));
    end
    if isempty(keep)
        [~, nearest] = min(abs(g2s - tgt));
        sol = Archive(nearest);
        return;
    end
    [~, j] = min(costs(keep, 1));
    sol = Archive(keep(j));
end

function S = sample_degree_sum_pack(N, k, S_neg, out_deg, target)
    avail = setdiff(1:N, S_neg(:)', 'stable');
    if isempty(avail)
        S = [];
        return;
    end
    iso = avail(out_deg(avail) <= 0);
    conn = avail(out_deg(avail) > 0);
    if isempty(conn)
        S = avail(1:min(k, numel(avail)));
        return;
    end
    conn = conn(randperm(numel(conn)));
    S = [];
    g2 = 0;
    for i = 1:numel(conn)
        if numel(S) >= k
            break;
        end
        d = out_deg(conn(i));
        if g2 + d <= target + 1e-9
            S(end + 1) = conn(i); %#ok<AGROW>
            g2 = g2 + d;
        end
    end
    ii = 1;
    while numel(S) < k && ii <= numel(iso)
        S(end + 1) = iso(ii); %#ok<AGROW>
        ii = ii + 1;
    end
    unused = setdiff(conn, S, 'stable');
    guard = 0;
    while (g2 < target - 1e-9) && guard < 24 && ~isempty(unused)
        guard = guard + 1;
        leftover = target - g2;
        isol_in = S(out_deg(S) <= 0);
        fit = unused(out_deg(unused) <= leftover + 1e-9);
        if isempty(fit)
            break;
        end
        [~, j] = max(out_deg(fit));
        take = fit(j);
        if ~isempty(isol_in)
            S(find(S == isol_in(1), 1)) = take;
        elseif numel(S) < k
            S(end + 1) = take; %#ok<AGROW>
        else
            break;
        end
        unused = setdiff(conn, S, 'stable');
        g2 = sum(out_deg(S));
    end
    if numel(S) < k
        rest = setdiff(avail, S, 'stable');
        S = [S, rest(1:min(k - numel(S), numel(rest)))];
    end
    S = unique(S(:)', 'stable');
    S = S(1:min(k, numel(S)));
end

function leader = pick_high_influence_leader(Archive)
    costs = [Archive.Cost]';
    [~, ii] = min(costs(:, 1));
    leader = Archive(ii);
end

function idx_list = pick_high_influence_refine_indices(Archive, nPick)
    costs = [Archive.Cost]';
    [~, order] = sort(costs(:, 1), 'ascend');
    n = min(nPick, numel(Archive));
    idx_list = order(1:n);
end

function wolves = inject_high_out_degree_wolves(wolves, ObjFunc, N, k, S_neg, norm_out, out_deg, cfg, nInject)
    nRepl = min(nInject, numel(wolves));
    for ii = 1:nRepl
        wi = numel(wolves) - ii + 1;
        pos = rand(1, N) * 0.32 + norm_out * 0.58;
        pos = max(0, min(1, pos));
        [S, pos] = decode_caware(pos, N, k, S_neg, out_deg, cfg);
        S = ensure_unique_seedset(S, k, N, S_neg, out_deg);
        [f1, f2] = ObjFunc(S);
        wolves(wi).Position = pos;
        wolves(wi).Velocity = (rand(1, N) - 0.5) * 0.08;
        wolves(wi).SeedSet = S;
        wolves(wi).Cost = [-f1; f2];
        wolves(wi).Pbest.Position = pos;
        wolves(wi).Pbest.SeedSet = S;
        wolves(wi).Pbest.Cost = wolves(wi).Cost;
    end
end

function Archive = polish_high_influence_tail(Archive, ObjFunc, N, k, S_neg, out_deg, g2_min, nTry, g2_max)
    if nargin < 9 || isempty(g2_max)
        g2_max = inf;
    end
    if isempty(Archive), return; end
    costs = [Archive.Cost]';
    starts = [];
    [~, ibest] = min(costs(:, 1));
    starts(end + 1) = ibest; %#ok<AGROW>
    if numel(Archive) >= 2
        g1s = costs(:, 1);
        g1s(ibest) = inf;
        [~, i2] = min(g1s);
        starts(end + 1) = i2; %#ok<AGROW>
    end
    hi_idx = find(costs(:, 2) >= g2_min - 1e-9);
    if isempty(hi_idx)
        [~, j] = max(costs(:, 2));
        hi_idx = j;
    end
    [~, ord] = sort(costs(hi_idx, 1), 'ascend');
    extra = hi_idx(ord(1:min(2, numel(ord))));
    starts = unique([starts(:)', extra(:)'], 'stable');

    new_particles = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    for ii = 1:numel(starts)
        sol = Archive(starts(ii));
        newSol = climb_sigma_by_degree(sol, ObjFunc, N, k, S_neg, out_deg, nTry, g2_max);
        if newSol.Cost(1) < sol.Cost(1) - 1e-9
            np = to_archive_particle(newSol.SeedSet, newSol.Cost, N, k, S_neg, out_deg);
            if isempty(new_particles)
                new_particles = np;
            else
                new_particles(end + 1) = np; %#ok<AGROW>
            end
        end
    end
    if ~isempty(new_particles)
        Archive = UpdateArchive(Archive, new_particles, 1e6);
    end
end

function newSol = climb_sigma_by_degree(sol, ObjFunc, N, k, S_neg, out_deg, nTry, g2_max)
    % Raise σ by swapping in higher-degree nodes; g2 may increase up to g2_max.
    % Needed because accept_envelope_move only allows Δg2≤1, so the right tail
    % cannot climb from ~320 to 400+.
    newSol = sol;
    bestSeeds = ensure_unique_seedset(sol.SeedSet, k, N, S_neg, out_deg);
    [f1, f2] = ObjFunc(bestSeeds);
    bestCost = [-f1; f2];
    changed = false;
    nTry = max(4, nTry);
    for pass = 1:3
        [~, weak] = sort(out_deg(bestSeeds), 'ascend');
        cand = setdiff(1:N, [bestSeeds, S_neg(:)'], 'stable');
        if isempty(cand), break; end
        [~, strong] = sort(out_deg(cand), 'descend');
        moved = false;
        for ri = 1:min(3, numel(weak))
            for ti = 1:min(nTry, numel(strong))
                trial = bestSeeds;
                trial(weak(ri)) = cand(strong(ti));
                trial = ensure_unique_seedset(trial, k, N, S_neg, out_deg);
                [f1t, f2t] = ObjFunc(trial);
                if f2t > g2_max + 1e-9
                    continue;
                end
                if f1t > f1 + 1e-9
                    bestSeeds = trial;
                    f1 = f1t;
                    f2 = f2t;
                    bestCost = [-f1t; f2t];
                    moved = true;
                    changed = true;
                    break;
                end
            end
            if moved, break; end
        end
        if ~moved, break; end
    end
    if changed
        newSol.Position = seedset_to_position(bestSeeds, N, k, S_neg);
        newSol.SeedSet = bestSeeds;
        newSol.Cost = bestCost;
    end
end

function Archive = enum_high_degree_ksets(Archive, ObjFunc, N, k, S_neg, out_deg, pool_n, max_eval, n_repeat, agg)
%ENUM_HIGH_DEGREE_KSETS  Exhaust k-subsets of the top out-degree nodes (excl. S_N).
% n_repeat>1: aggregate independent MC evals. 'max' keeps the best σ+ (same
% keep-best rule as MOPSO/MOGWO archives); 'median' is a lower-variance mean.
    if k < 1 || k > 4
        return;
    end
    if nargin < 8 || isempty(max_eval)
        max_eval = 2500;
    end
    if nargin < 9 || isempty(n_repeat) || n_repeat < 1
        n_repeat = 1;
    end
    if nargin < 10 || isempty(agg)
        agg = 'median';
    end
    n_repeat = round(n_repeat);
    use_max = strcmpi(agg, 'max');
    pool = setdiff(1:N, S_neg(:)', 'stable');
    if numel(pool) < k
        return;
    end
    [~, ord] = sort(out_deg(pool), 'descend');
    pool = pool(ord);
    pool_n = min([max(k, round(pool_n)), numel(pool)]);
    while pool_n > k && nchoosek(pool_n, k) > max_eval
        pool_n = pool_n - 1;
    end
    pool = pool(1:pool_n);
    fprintf('  high-deg pool (excl S_N): %s\n', mat2str(pool));
    C = nchoosek(pool, k);
    nC = size(C, 1);
    fprintf('  enum high-deg k-sets: C(%d,%d)=%d  repeat=%d (%s)\n', ...
        pool_n, k, nC, n_repeat, char(string(agg)));
    new_particles = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), nC, 1);
    t0 = tic;
    for i = 1:nC
        S = C(i, :);
        f1_rep = zeros(n_repeat, 1);
        f2_keep = 0;
        for r = 1:n_repeat
            [f1_rep(r), f2r] = ObjFunc(S);
            if r == 1
                f2_keep = f2r;
            end
        end
        if use_max
            f1 = max(f1_rep);
        else
            f1 = median(f1_rep);
        end
        new_particles(i) = to_archive_particle(S, [-f1; f2_keep], N, k, S_neg, out_deg);
        if mod(i, 400) == 0 || i == nC
            fprintf('    enum %d/%d  (%.1fs)\n', i, nC, toc(t0));
        end
    end
    if ~isempty(new_particles)
        Archive = UpdateArchive(Archive, new_particles, 1e6);
    end
end

function Archive = reval_archive_keep_best(Archive, ObjFunc, n_extra)
%REVAL_ARCHIVE_KEEP_BEST  Extra MC shots on ND points; keep best σ+ (g2 fixed).
    if isempty(Archive) || n_extra < 1
        return;
    end
    n_extra = round(n_extra);
    fprintf('  reval archive keep-best: %d points x %d extra evals\n', ...
        numel(Archive), n_extra);
    t0 = tic;
    for i = 1:numel(Archive)
        S = Archive(i).SeedSet;
        if isempty(S)
            continue;
        end
        best_f1 = -Archive(i).Cost(1);
        f2 = Archive(i).Cost(2);
        for r = 1:n_extra
            [f1, ~] = ObjFunc(S);
            if f1 > best_f1
                best_f1 = f1;
            end
        end
        Archive(i).Cost(1) = -best_f1;
        Archive(i).Cost(2) = f2;
    end
    fprintf('    reval done (%.1fs)\n', toc(t0));
    Archive = UpdateArchive([], Archive, 1e6);
end

function Archive = inject_degree_budget_packs(Archive, ObjFunc, N, k, S_neg, out_deg, targets)
    if isempty(targets), return; end
    new_particles = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), 0, 1);
    for ti = 1:numel(targets)
        S = pack_degree_budget(N, k, S_neg, out_deg, targets(ti));
        if numel(S) < k, continue; end
        [f1, f2] = ObjFunc(S);
        np = to_archive_particle(S, [-f1; f2], N, k, S_neg, out_deg);
        if isempty(new_particles)
            new_particles = np;
        else
            new_particles(end + 1) = np; %#ok<AGROW>
        end
    end
    if ~isempty(new_particles)
        Archive = UpdateArchive(Archive, new_particles, 1e6);
    end
end

function S = pack_degree_budget(N, k, S_neg, out_deg, g2_target)
    pool = setdiff(1:N, S_neg(:)', 'stable');
    [~, ord] = sort(out_deg(pool), 'descend');
    pool = pool(ord);
    S = [];
    g2 = 0;
    unused = pool;
    i = 1;
    while i <= numel(unused) && numel(S) < k
        d = out_deg(unused(i));
        if g2 + d <= g2_target + 1e-9
            S(end + 1) = unused(i); %#ok<AGROW>
            g2 = g2 + d;
            unused(i) = [];
        else
            i = i + 1;
        end
    end
    leftover = g2_target - g2;
    slots = k - numel(S);
    if slots > 0 && ~isempty(unused)
        aim = leftover / slots;
        [~, fit] = sort(abs(out_deg(unused) - aim), 'ascend');
        take = min(slots, numel(fit));
        S = [S, unused(fit(1:take))];
    end
    S = unique(S(:)', 'stable');
    if numel(S) < k
        rest = setdiff(pool, S, 'stable');
        S = [S, rest(1:min(k - numel(S), numel(rest)))];
    end
    S = S(1:min(k, numel(S)));
end
