function refData = exact_pareto_enumeration(dsName, R_ref, refSeed)
%EXACT_PARETO_ENUMERATION  100% exhaustive enumeration of all C(|U|, kP) seed sets
%   for small graphs (Dolphins: 32,509; CSAarhus: 30,856) under an independent
%   CRN test stream of R_ref replicates.
if nargin < 2 || isempty(R_ref), R_ref = 1000; end
if nargin < 3 || isempty(refSeed), refSeed = 20269901; end

net = load_network_revised(dsName);
nComb = nchoosek(numel(net.U), net.kP);
if nComb > 200000
    error('exact_pareto_enumeration:TooLarge', '%s has %d combinations (>200,000).', dsName, nComb);
end

fprintf('[EXACT] %s: N=%d, k=%d, |U|=%d, C(|U|,k)=%d, R_ref=%d, seed=%d\n', ...
    dsName, net.N, net.kP, numel(net.U), nComb, R_ref, refSeed);

rng(refSeed, 'twister');
mcRef = uint32(randi([1, intmax('int32') - 1], R_ref, 1));
combos = nchoosek(net.U(:)', net.kP);
g2_all = sum(net.out_deg(combos), 2);

N = net.N; rp = net.rp; ci = net.ci; av = net.av; S_neg = net.S_neg;
sigP = zeros(nComb, 1);
sigN = zeros(nComb, 1);

t0 = tic;
% Serial chunked loop (zero parpool overhead/RAM risk; prints progress every 8 chunks)
nChunks = min(64, nComb);
edges = round(linspace(1, nComb + 1, nChunks + 1));
for ch = 1:nChunks
    i1 = edges(ch); i2 = edges(ch+1) - 1;
    m = i2 - i1 + 1;
    subC = combos(i1:i2, :);
    st = zeros(N, 1);
    st(S_neg) = -1;
    for j = 1:m
        s = subC(j, :);
        st(s) = 1;
        [p, n] = cltm_mc_trace_mex(rp, ci, av, st, 1.0, mcRef);
        sigP(i1 + j - 1) = mean(p);
        sigN(i1 + j - 1) = mean(n);
        st(s) = 0;
    end
    if mod(ch, 16) == 0 || ch == nChunks
        fprintf('  [EXACT %s] %d/%d (%.1f%%) elapsed=%.1fs\n', dsName, i2, nComb, 100*i2/nComb, toc(t0));
    end
end
elapsed = toc(t0);

F_min = [-sigP, g2_all];
[~, idxKeep] = pareto_nd_2d(F_min);
ref_F_min = F_min(idxKeep, :);
ref_sigN = sigN(idxKeep);
ref_seeds = combos(idxKeep, :);
ref_F_norm = normalize_objectives(ref_F_min, net.N, net.C_min, net.C_max);
ref_hv = calculate_HV(ref_F_norm, [1.05, 1.05]);

fprintf('[EXACT] %s done in %.1f s | True PF size = %d | Fixed-bound HV = %.6f | max sigma_P = %.3f (g2=%d)\n', ...
    dsName, elapsed, size(ref_F_min, 1), ref_hv, -min(ref_F_min(:,1)), max(ref_F_min(:,2)));

outDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised', 'Results', 'reference_fronts');
if ~isfolder(outDir), mkdir(outDir); end

refData = struct();
refData.dataset = dsName;
refData.type = 'exact_true_pareto_front';
refData.n_enumerated = nComb;
refData.R_ref = R_ref;
refData.refSeed = refSeed;
refData.N = net.N; refData.kP = net.kP; refData.C_min = net.C_min; refData.C_max = net.C_max;
refData.S_neg = net.S_neg;
refData.F_min = ref_F_min;
refData.F_norm = ref_F_norm;
refData.sigma_P = -ref_F_min(:, 1);
refData.sigma_N = ref_sigN;
refData.g2 = ref_F_min(:, 2);
refData.seeds = ref_seeds;
refData.hv_fixed = ref_hv;
refData.elapsed_s = elapsed;

save(fullfile(outDir, sprintf('%s_ref.mat', dsName)), 'refData');

seedStr = cell(size(ref_seeds, 1), 1);
for i = 1:size(ref_seeds, 1)
    seedStr{i} = strjoin(string(sort(ref_seeds(i, :))), ';');
end
T = table(refData.sigma_P, refData.sigma_N, refData.g2, ref_F_norm(:,1), ref_F_norm(:,2), seedStr, ...
    'VariableNames', {'sigma_P','sigma_N','g2','f1_norm','f2_norm','seeds'});
writetable(T, fullfile(outDir, sprintf('%s_ref.csv', dsName)));
end
