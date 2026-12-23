function test_cltm_mex
%TEST_CLTM_MEX  Compile (if needed), check statistical agreement, time backends.
%
%   cd('matlab/models')  or  addpath matlab/models
%   test_cltm_mex

    thisDir = fileparts(mfilename('fullpath'));
    addpath(thisDir);

    try
        compile_cltm_mex();
    catch ME
        warning('test_cltm_mex:CompileFailed', '%s', ME.message);
        fprintf('Will still time MATLAB CSR / legacy.\n');
    end

    rng(20260519);
    N = 80;
    L = 3;
    A_list = cell(L, 1);
    for l = 1:L
        A = sprand(N, N, 0.04);
        A = spones(A);
        A(1:N+1:end) = 0;
        col = full(sum(A, 1));
        for j = 1:N
            if col(j) > 1
                A(:, j) = A(:, j) / col(j);
            end
        end
        A_list{l} = A;
    end
    k = max(2, round(0.05 * N));
    S_pos = 1:k;
    S_neg = (k + 1):(2 * k);
    MC = 400;
    opts = struct('useAsync', true, 'layerWeights', [0.5, 0.3, 0.2]);

    results = struct();
    backends = {'legacy', 'csr'};
    if exist('cltm_mc_mex', 'file') == 3
        backends{end + 1} = 'mex'; %#ok<AGROW>
    end

    for i = 1:numel(backends)
        be = backends{i};
        setenv('MOIM_CLTM_BACKEND', be);
        clear CLTM_propagation
        tic;
        [p, n] = CLTM_propagation(A_list, S_pos, S_neg, MC, false, opts);
        t = toc;
        results.(be) = struct('pos', p, 'neg', n, 'time', t);
        fprintf('  %-7s  pos=%.3f  neg=%.3f  %.3fs\n', be, p, n, t);
    end

    if isfield(results, 'csr') && isfield(results, 'legacy')
        d = abs(results.csr.pos - results.legacy.pos);
        fprintf('CSR vs legacy |Δ pos| = %.3f (MC=%d, expect O(sqrt(var/MC)))\n', d, MC);
        if d > 8
            warning('test_cltm_mex:CsrDrift', 'CSR mean drifted more than expected vs legacy.');
        end
    end
    if isfield(results, 'mex') && isfield(results, 'csr')
        d = abs(results.mex.pos - results.csr.pos);
        fprintf('MEX vs CSR    |Δ pos| = %.3f\n', d);
        if d > 8
            warning('test_cltm_mex:MexDrift', 'MEX mean drifted more than expected vs CSR.');
        end
        if results.mex.time > 0
            fprintf('Speedup MEX/legacy = %.1fx,  MEX/CSR = %.1fx (serial)\n', ...
                results.legacy.time / results.mex.time, ...
                results.csr.time / results.mex.time);
        end
        setenv('MOIM_CLTM_BACKEND', 'mex');
        clear CLTM_propagation
        tic;
        [p_par, ~] = CLTM_propagation(A_list, S_pos, S_neg, MC, true, opts);
        t_par = toc;
        fprintf('  mex+OpenMP  pos=%.3f  %.3fs  (vs serial mex %.3fs, %.1fx)\n', ...
            p_par, t_par, results.mex.time, results.mex.time / max(t_par, eps));
    end

    setenv('MOIM_CLTM_BACKEND', '');
    clear CLTM_propagation
    fprintf('test_cltm_mex done.\n');
end
