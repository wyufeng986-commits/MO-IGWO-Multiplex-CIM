function run_stage0_audit()
%RUN_STAGE0_AUDIT  Stage 0 read-only audit of MATLAB environment, datasets, MEX, and determinism.
projDir = fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))));
matDir  = fullfile(projDir, 'matlab');
outDir  = fullfile(projDir, 'MO_IGWO_Project', 'Revised');
logFile = fullfile(outDir, 'Logs', 'stage0_audit.log');
if ~isfolder(fullfile(outDir, 'Logs')), mkdir(fullfile(outDir, 'Logs')); end
if ~isfolder(fullfile(outDir, 'Tables')), mkdir(fullfile(outDir, 'Tables')); end
if isfile(logFile), delete(logFile); end
diary(logFile);

fprintf('=== STAGE 0 MATLAB AUDIT ===\n');
fprintf('Timestamp: %s\n', char(datetime('now')));
v = ver;
for i = 1:numel(v)
    fprintf('  Toolbox: %-45s %s %s\n', v(i).Name, v(i).Version, v(i).Release);
end
hasPar = any(strcmp({v.Name}, 'Parallel Computing Toolbox'));
hasStats = any(strcmp({v.Name}, 'Statistics and Machine Learning Toolbox'));
fprintf('Has Parallel Computing Toolbox: %d\n', hasPar);
fprintf('Has Statistics Toolbox: %d\n', hasStats);
fprintf('CPU cores (feature numcores): %d\n', feature('numcores'));

cd(matDir);
addpath(matDir, fullfile(matDir, 'models'), fullfile(matDir, 'algorithms'), fullfile(matDir, 'utils'));

% Verify MEX exists
fprintf('cltm_mc_trace_mex exist code: %d\n', exist('cltm_mc_trace_mex', 'file'));
fprintf('cltm_mc_mex exist code: %d\n', exist('cltm_mc_mex', 'file'));

% Check determinism & multilayer-vs-effective equivalence on CSAarhus (3-layer) and CElegans (3-layer)
dsCheck = {'Dolphins', 'CSAarhus', 'Oryctolagus', 'CElegans'};
rows = {};
for di = 1:numel(dsCheck)
    ds = dsCheck{di};
    switch ds
        case 'Dolphins',    fp = 'dataset/algperf/Dolphins/Dolphins_adj.mat';
        case 'CSAarhus',    fp = 'dataset/CSAarhus_Multiplex_Social/CSAarhus_social_adj.mat';
        case 'Oryctolagus', fp = 'dataset/Oryctolagus_Multiplex_Genetic/Oryctolagus_genetic_adj.mat';
        case 'CElegans',    fp = 'dataset/CElegans_Multiplex_Neuronal/CElegans_neuronal_adj.mat';
    end
    d = load(fullfile(matDir, fp));
    if isfield(d, 'A_cells'), Ac = d.A_cells; elseif isfield(d, 'A_cell'), Ac = d.A_cell; else, Ac = d.A; end
    if ~isfield(d, 'adjacencyConvention') || strcmp(string(d.adjacencyConvention), 'legacy_target_to_source')
        for l = 1:numel(Ac), Ac{l} = Ac{l}'; end
    end
    L = numel(Ac); N = size(Ac{1}, 1);
    A_ml = cell(L, 1); out_deg = zeros(N, 1); ec = zeros(1, L);
    for l = 1:L
        Al = spones(sparse(double(Ac{l})));
        cs = full(sum(Al, 1)); nz = cs > 1;
        if any(nz), Al(:, nz) = Al(:, nz) ./ cs(nz); end
        A_ml{l} = Al;
        out_deg = out_deg + full(sum(spones(Al), 2));
        ec(l) = nnz(Al);
    end
    w_l = sqrt(ec) / sum(sqrt(ec));
    A_eff = w_l(1) * A_ml{1};
    for l = 2:L, A_eff = A_eff + w_l(l) * A_ml{l}; end
    [rows_i, cols_j, vals] = find(A_eff');
    rp = int32([0; cumsum(accumarray(cols_j, 1, [N, 1]))]);
    ci = int32(rows_i - 1);
    av = double(vals);

    k = max(1, round(0.05 * N));
    [~, ord] = sort(out_deg, 'descend');
    S_neg = ord(1:k)';
    avail = setdiff(1:N, S_neg, 'stable');
    rng(42, 'twister');
    S_pos = sort(avail(randperm(numel(avail), k)));
    st = zeros(N, 1); st(S_pos) = 1; st(S_neg) = -1;
    mcSeeds = uint32(randi([1, intmax('int32')-1], 200, 1));

    % Determinism check (async)
    t0 = tic;
    [p1, n1, cr1, fr1] = cltm_mc_trace_mex(rp, ci, av, st, 1.0, mcSeeds);
    dt_ms = toc(t0) * 1000;
    [p2, n2, cr2, fr2] = cltm_mc_trace_mex(rp, ci, av, st, 1.0, mcSeeds);
    maxDiffAsync = max([abs(p1(:)-p2(:)); abs(n1(:)-n2(:)); abs(cr1(:)-cr2(:)); abs(fr1(:)-fr2(:))]);
    creditSumErr = abs(sum(cr1(S_pos)) - mean(p1));
    creditNonSeed = max(abs(cr1(setdiff(1:N, S_pos))));

    % Check max incoming weight sum <= 1
    maxColSum = max(full(sum(A_eff, 1)));
    hasDiag = full(any(diag(A_eff) > 0));
    fprintf('  %-11s: dt=%.2f ms/eval(R=200), detErr=%.1e, sum(credit)-mean(pos)=%.1e, nonSeedCr=%.1e, maxColSum=%.6f, hasDiag=%d, pos=%.3f, neg=%.3f\n', ...
        ds, dt_ms, maxDiffAsync, creditSumErr, creditNonSeed, maxColSum, hasDiag, mean(p1), mean(n1));
    rows(end+1, :) = {ds, N, L, k, dt_ms, maxDiffAsync, creditSumErr, creditNonSeed, maxColSum, hasDiag, mean(p1), mean(n1)}; %#ok<AGROW>
end

T = cell2table(rows, 'VariableNames', ...
    {'dataset','N','L','k','ms_per_200mc','det_max_err','credit_sum_err','nonseed_credit_max','max_col_sum','has_self_loop','sample_pos','sample_neg'});
writetable(T, fullfile(outDir, 'Tables', 'stage0_mex_sanity.csv'));

% Estimate exact enumeration time for Dolphins (32509) and CSAarhus (30856)
dt_dol = rows{1, 5};
dt_cs  = rows{2, 5};
fprintf('\nEstimated single-thread exact enumeration time (R=200):\n');
fprintf('  Dolphins  (32,509 sets): %.1f s (%.1f min)\n', 32509 * dt_dol / 1000, 32509 * dt_dol / 60000);
fprintf('  CSAarhus  (30,856 sets): %.1f s (%.1f min)\n', 30856 * dt_cs / 1000, 30856 * dt_cs / 60000);
fprintf('=== STAGE 0 MATLAB AUDIT COMPLETE ===\n');
diary off;
end
