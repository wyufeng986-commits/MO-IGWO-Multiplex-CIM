function run_stage10_layer_weight_sensitivity(datasets, schemes, nRuns, budget)
%RUN_STAGE10_LAYER_WEIGHT_SENSITIVITY  Layer-weight sensitivity on loop-free directed multiplexes.
%   Schemes:
%     sqrt     w_l proportional to sqrt(|E_l|), the default weighting
%     equal    w_l = 1/L
%     invsqrt  w_l proportional to 1/sqrt(|E_l|)
%   Layer arc counts |E_l| are counted after strict self-loop removal.
%   Four discrete algorithms, B=2000, 30 paired runs, uniform thresholds.
%   Seeds and shared initialization follow Stage 6 at B=2000.
%   The effective matrix and its CSR arrays are rebuilt for every scheme,
%   so the final re-evaluation uses the same weights
%   as MO-IGWO.
%   Single-process and resumable.
if nargin < 1 || isempty(datasets)
    datasets = {'CKM_Peoria','Oryctolagus','CElegans','Plasmodium'};
end
if nargin < 2 || isempty(schemes)
    schemes = {'equal','invsqrt','sqrt'};
end
if nargin < 3 || isempty(nRuns), nRuns = 30; end
if nargin < 4 || isempty(budget), budget = 2000; end
if ischar(datasets) || isstring(datasets), datasets = cellstr(datasets); end
if ischar(schemes) || isstring(schemes), schemes = cellstr(schemes); end

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();
set_cltm_threshold_spec('Uniform');

revDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised');
resRoot = fullfile(revDir, 'Results', 'layer_weight_sensitivity');
logDir = fullfile(revDir, 'Logs');
if ~isfolder(resRoot), mkdir(resRoot); end
if ~isfolder(logDir), mkdir(logDir); end
diary(fullfile(logDir, 'stage10_layer_weight_sensitivity.log'));

fprintf('=== STAGE 10: LAYER-WEIGHT SENSITIVITY START: %s ===\n', char(datetime('now')));
fprintf('datasets=%s | schemes=%s | nRuns=%d | B=%d\n', ...
    strjoin(datasets, ','), strjoin(schemes, ','), nRuns, budget);
tAll = tic;

algs = {'MO_IGWO_v4'};
popSize = 40; archiveSize = 100; R_train = 200; R_test = 1000;
all9 = {'Dolphins','NetScience','WS200','ER200','BA200','CSAarhus','Oryctolagus','CElegans','Plasmodium'};

for mi = 1:numel(schemes)
    scheme = schemes{mi};
    for di = 1:numel(datasets)
        ds = datasets{di};
        baseNet = load_network_revised(ds);
        net = apply_layer_weights(baseNet, scheme);
        if strcmp(ds, 'CKM_Peoria')
            dsSeedBase = 20261218 + 70000;
        else
            origIdx = find(strcmp(all9, ds), 1);
            if isempty(origIdx), error('Unknown dataset: %s', ds); end
            dsSeedBase = 20261217 + 10000 * origIdx;
        end

        outDir = fullfile(resRoot, scheme, ds);
        if ~isfolder(outDir), mkdir(outDir); end
        fprintf('\n[S10-LW] %s | %s | B=%d | edges=%s | weights=%s | seedBase=%d\n', ...
            scheme, ds, budget, mat2str(net.nnz_per_layer), mat2str(net.w_l, 6), dsSeedBase);
        tSub = tic;
        doneCnt = 0; totCnt = nRuns * numel(algs);

        for r = 1:nRuns
            seed = dsSeedBase + 97 * r;
            rng(seed, 'twister');
            mcS = uint32(randi([1, intmax('int32')-1], R_train, 1));
            mcT = uint32(randi([1, intmax('int32')-1], R_test, 1));
            initSets = make_shared_init_revised(net, popSize);

            for ai = 1:numel(algs)
                algName = algs{ai};
                matFile = fullfile(outDir, sprintf('r%02d_%s.mat', r, algName));
                if isfile(matFile)
                    prev = load(matFile, 'experiment');
                    if isfield(prev.experiment, 'budget') && prev.experiment.budget == budget
                        doneCnt = doneCnt + 1;
                        continue;
                    end
                    fprintf('  recomputing %s because its stored budget is not %d\n', matFile, budget);
                end

                algHash = sum(double(algName)) * 7;
                rng(seed + algHash, 'twister');
                switch algName
                    case 'MO_IGWO_v4'
                        o = struct('popSize', popSize, 'MC', R_train, 'mcSeeds', mcS, ...
                            'useAsync', 1, 'initSets', initSets, ...
                            'useCredit', true, 'useFrontier', true);
                        [A, st] = MO_IGWO_v4_rev(net.A_ml, net.w_l, net.S_neg, net.out_deg, ...
                            net.kP, budget, archiveSize, o);
                end

                nA = numel(A);
                sigP = zeros(nA, 1); sigN = zeros(nA, 1); g2 = zeros(nA, 1);
                seedsMat = zeros(nA, net.kP);
                for j = 1:nA
                    sj = sort(unique(A(j).SeedSet(:)'));
                    if numel(sj) ~= net.kP || any(~ismember(sj, net.U))
                        sj = repair_fixed_cardinality(sj, net.U, net.kP, []);
                    end
                    seedsMat(j, :) = sj;
                    z = zeros(net.N, 1); z(net.S_neg) = -1; z(sj) = 1;
                    [p, n] = cltm_mc_eval(net.rp, net.ci, net.av, z, 1.0, mcT);
                    sigP(j) = mean(p); sigN(j) = mean(n); g2(j) = sum(net.out_deg(sj));
                end
                [F_nd, keepIdx] = pareto_nd_2d([-sigP, g2]);
                sigP_nd = -F_nd(:, 1); sigN_nd = sigN(keepIdx); g2_nd = F_nd(:, 2);
                Fn = normalize_objectives(F_nd, net.N, net.C_min, net.C_max);
                hv = calculate_HV(Fn, [1.05, 1.05]);
                spacing = calculate_spacing(Fn);
                [maxSp, imax] = max(sigP_nd);
                minCost = min(g2_nd);
                costAtMaxSp = g2_nd(imax);

                experiment = struct( ...
                    'dataset', ds, 'algorithm', algName, 'run_id', r, ...
                    'budget', budget, 'weight_scheme', scheme, ...
                    'layer_weights', net.w_l, 'nnz_per_layer', net.nnz_per_layer, ...
                    'self_loops_removed', net.self_loops_removed, ...
                    'seed', seed, 'alg_seed', seed + algHash, ...
                    'unique_evals', st.evals, 'cacheHits', st.cacheHits, ...
                    'runtime_s', st.runtime_s, 'n_nd', size(F_nd, 1), ...
                    'HV_fixed', hv, 'Spacing', spacing, ...
                    'max_sigma_P', maxSp, 'min_g2', minCost, 'g2_at_max_sigma_P', costAtMaxSp, ...
                    'mean_g2', mean(g2_nd), 'mean_sigma_P', mean(sigP_nd), ...
                    'sigma_P', sigP_nd, 'sigma_N', sigN_nd, ...
                    'g2', g2_nd, 'seeds', seedsMat(keepIdx, :), ...
                    'initSets', initSets, ...
                    'R_train', R_train, 'R_test', R_test, 'C_min', net.C_min, 'C_max', net.C_max);
                save(matFile, 'experiment');
                doneCnt = doneCnt + 1;
            end
            if mod(r, 5) == 0 || r == nRuns
                fprintf('  %s %s progress: run %d/%d (%d/%d files), elapsed %.1f s\n', ...
                    scheme, ds, r, nRuns, doneCnt, totCnt, toc(tSub));
            end
        end
        fprintf('  done %d/%d in %.1f s\n', doneCnt, totCnt, toc(tSub));
    end
end

fprintf('\n=== STAGE 10 LAYER-WEIGHT SENSITIVITY COMPLETE in %.1f s (%.1f min) ===\n', toc(tAll), toc(tAll)/60);
diary off;
end

function net = apply_layer_weights(net, scheme)
ec = double(net.nnz_per_layer(:)');
switch scheme
    case 'sqrt'
        raw = sqrt(ec);
    case 'equal'
        raw = ones(size(ec));
    case 'invsqrt'
        if any(ec <= 0)
            error('Inverse-square-root weights require every layer to contain at least one arc.');
        end
        raw = 1 ./ sqrt(ec);
    otherwise
        error('Unknown layer-weight scheme: %s', scheme);
end
w = raw / sum(raw);
A_eff = w(1) * net.A_ml{1};
for l = 2:net.L
    A_eff = A_eff + w(l) * net.A_ml{l};
end
[rows_i, cols_j, vals] = find(A_eff');
N = net.N;
net.w_l = w;
net.A_eff = A_eff;
net.rp = int32([0; cumsum(accumarray(cols_j, 1, [N, 1]))]);
net.ci = int32(rows_i - 1);
net.av = double(vals);
end
