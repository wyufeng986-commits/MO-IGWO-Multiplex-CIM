function run_negative_seed_robustness()
%RUN_NEGATIVE_SEED_ROBUSTNESS  Stage 4B: Negative-seed robustness on 4 directed
%   empirical multiplexes (CKM_Peoria, Oryctolagus, CElegans, Plasmodium),
%   strictly loop-free, 10 paired CRN runs, B=2000, 2 algorithms:
%   MO_IGWO_v4 and NSGA2.
%   Strategies:
%     N1_top_outdeg  - highest total out-degree (baseline)
%     N2_random      - uniformly random kN nodes (shared across algs per run r)
%     N3_betweenness - highest directed betweenness centrality on A_eff support
%   Single-process, resumable, zero parpool.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();

revDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised');
resRoot = fullfile(revDir, 'Results', 'negative_seed_robustness');
if ~isfolder(resRoot), mkdir(resRoot); end
logFile = fullfile(revDir, 'Logs', 'stage4_neg_seed_robustness.log');
diary(logFile);

fprintf('=== STAGE 4B: NEGATIVE-SEED ROBUSTNESS START: %s ===\n', char(datetime('now')));
tAll = tic;

datasets = {'CKM_Peoria','Oryctolagus','CElegans','Plasmodium'};
strats   = {'N1_top_outdeg','N2_random','N3_betweenness'};
algs     = {'MO_IGWO_v4','NSGA2'};
nRuns = 10; B = 2000; popSize = 40; archiveSize = 100;
R_train = 200; R_test = 1000; contMaxIter = 150;
baseSeed = 20265400;

for di = 1:numel(datasets)
    ds = datasets{di};
    baseNet = load_network_revised(ds);
    % Precompute directed betweenness on binary support of A_eff
    [ei, ej] = find(baseNet.A_eff > 0);
    G = digraph(ei, ej, [], baseNet.N);
    bc = centrality(G, 'betweenness');
    [~, ordBC] = sort(bc, 'descend');
    sneg_bc = sort(ordBC(1:baseNet.kN)');

    for si = 1:numel(strats)
        stName = strats{si};
        outDir = fullfile(resRoot, ds, stName);
        if ~isfolder(outDir), mkdir(outDir); end
        fprintf('\n[NEG] %s | %s (kP=%d, kN=%d)\n', ds, stName, baseNet.kP, baseNet.kN);
        tSub = tic;
        doneCnt = 0; totCnt = nRuns * numel(algs);
        for r = 1:nRuns
            seed = baseSeed + 10000*di + 1000*si + 97*r;
            rng(seed, 'twister');
            net = baseNet;
            if strcmp(stName, 'N2_random')
                net.S_neg = sort(randperm(net.N, net.kN));
            elseif strcmp(stName, 'N3_betweenness')
                net.S_neg = sneg_bc;
            end
            net.U = setdiff(1:net.N, net.S_neg, 'stable');
            u_deg = sort(net.out_deg(net.U), 'ascend');
            net.C_min = sum(u_deg(1:net.kP));
            net.C_max = sum(u_deg(end-net.kP+1:end));

            mcS = uint32(randi([1, intmax('int32')-1], R_train, 1));
            mcT = uint32(randi([1, intmax('int32')-1], R_test, 1));
            initSets = make_shared_init_revised(net, popSize);

            for ai = 1:numel(algs)
                algName = algs{ai};
                matFile = fullfile(outDir, sprintf('r%02d_%s.mat', r, algName));
                if isfile(matFile), doneCnt = doneCnt + 1; continue; end
                rng(seed + sum(double(algName))*7, 'twister');
                switch algName
                    case 'MO_IGWO_v4'
                        o = struct('popSize', popSize, 'MC', R_train, 'mcSeeds', mcS, 'useAsync', 1, 'initSets', initSets);
                        [A, st] = MO_IGWO_v4(net.A_ml, net.w_l, net.S_neg, net.out_deg, net.kP, B, archiveSize, o);
                        st.totalCalls = st.evals + st.cacheHits;
                    case 'NSGA2'
                        [A, st] = local_nsga2_cont(net, popSize, B, archiveSize, contMaxIter, mcS);
                end
                nA = numel(A);
                sigP = zeros(nA, 1); sigN = zeros(nA, 1); g2 = zeros(nA, 1);
                for j = 1:nA
                    sj = sort(unique(A(j).SeedSet(:)'));
                    if numel(sj) ~= net.kP || any(~ismember(sj, net.U))
                        sj = repair_fixed_cardinality(sj, net.U, net.kP, []);
                    end
                    z = zeros(net.N, 1); z(net.S_neg) = -1; z(sj) = 1;
                    [p, n] = cltm_mc_trace_mex(net.rp, net.ci, net.av, z, 1.0, mcT);
                    sigP(j) = mean(p); sigN(j) = mean(n); g2(j) = sum(net.out_deg(sj));
                end
                [F_nd, keepIdx] = pareto_nd_2d([-sigP, g2]);
                Fn = normalize_objectives(F_nd, net.N, net.C_min, net.C_max);
                hv = calculate_HV(Fn, [1.05, 1.05]);
                experiment = struct('dataset', ds, 'strategy', stName, 'run_id', r, ...
                    'algorithm', algName, 'seed', seed, 'S_neg', net.S_neg, ...
                    'C_min', net.C_min, 'C_max', net.C_max, 'unique_evals', st.evals, ...
                    'runtime_s', st.runtime_s, 'n_nd', size(F_nd,1), 'HV_fixed', hv, ...
                    'sigma_P', -F_nd(:,1), 'sigma_N', sigN(keepIdx), 'g2', F_nd(:,2));
                save(matFile, 'experiment');
                doneCnt = doneCnt + 1;
            end
        end
        fprintf('  done %d/%d in %.1f s\n', doneCnt, totCnt, toc(tSub));
    end
end
fprintf('=== STAGE 4B COMPLETE in %.1f s (%.1f min) ===\n', toc(tAll), toc(tAll)/60);
diary off;
end

function [Archive, st] = local_nsga2_cont(net, popSize, budget, archiveSize, maxIter, mcS)
cache = containers.Map('KeyType','char','ValueType','any');
evals = 0; calls = 0; N = net.N; k = net.kP; S_neg = net.S_neg; out_deg = net.out_deg;
    function [f1, f2] = obj(seeds)
        calls = calls + 1; seeds = sort(unique(seeds(:)'));
        key = sprintf('%d,', seeds);
        if isKey(cache, key), c = cache(key); f1 = c(1); f2 = c(2); return; end
        if evals >= budget, error('NegNSGA:Budget', 'done'); end
        evals = evals + 1;
        z = zeros(N, 1); z(S_neg) = -1; z(seeds) = 1;
        p = cltm_mc_trace_mex(net.rp, net.ci, net.av, z, 1.0, mcS);
        f1 = mean(p); f2 = sum(out_deg(seeds));
        cache(key) = [f1, f2];
    end
t0 = tic;
try, evalc('NSGA2(@obj, N, k, popSize, maxIter, archiveSize, out_deg, S_neg);');
catch ME, if ~strcmp(ME.identifier, 'NegNSGA:Budget'), rethrow(ME); end, end
st.runtime_s = toc(t0); st.evals = evals; st.totalCalls = calls;
kl = keys(cache); C = zeros(numel(kl), 2); S = cell(numel(kl), 1);
for i = 1:numel(kl), c = cache(kl{i}); C(i,:) = [-c(1), c(2)]; S{i} = sscanf(kl{i}, '%d,')'; end
[~, idx] = pareto_nd_2d(C);
if numel(idx) > archiveSize, idx = idx(round(linspace(1, numel(idx), archiveSize))); end
Archive = struct('SeedSet', {}, 'Cost', {});
for i = 1:numel(idx), Archive(i) = struct('SeedSet', S{idx(i)}, 'Cost', C(idx(i),:)'); end
end
