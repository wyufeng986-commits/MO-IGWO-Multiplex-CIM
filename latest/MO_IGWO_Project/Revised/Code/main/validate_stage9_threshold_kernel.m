function validate_stage9_threshold_kernel()
%VALIDATE_STAGE9_THRESHOLD_KERNEL  Check uniform equivalence and threshold moments.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();

logDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised', 'Logs');
if ~isfolder(logDir), mkdir(logDir); end
diary(fullfile(logDir, 'stage9_kernel_validation.log'));
fprintf('=== STAGE 9 KERNEL VALIDATION START: %s ===\n', char(datetime('now')));

if exist('cltm_mc_trace_thr_mex', 'file') ~= 3
    compile_cltm_trace_thr_mex();
end

nets = {'CKM_Peoria', 'CElegans'};
maxAbs = 0;
nCmp = 0;
for di = 1:numel(nets)
    net = load_network_revised(nets{di});
    rng(20261220, 'twister');
    seeds = net.U(1:net.kP);
    z = zeros(net.N, 1); z(net.S_neg) = -1; z(seeds) = 1;
    mc = uint32(randi([1, intmax('int32')-1], 40, 1));
    [p0, n0, c0, f0] = cltm_mc_trace_mex(net.rp, net.ci, net.av, z, 1.0, mc);
    [p1, n1, c1, f1] = cltm_mc_trace_thr_mex(net.rp, net.ci, net.av, z, 1.0, mc, 0, 1, 1, zeros(net.N, 1));
    d = max([abs(p0 - p1); abs(n0 - n1); abs(c0 - c1); abs(f0 - f1)]);
    maxAbs = max(maxAbs, d);
    nCmp = nCmp + 1;
    fprintf('uniform match %s maxAbs=%.3e\n', nets{di}, d);
end

% Empirical Beta moments from inverse-transform samples in MATLAB, plus
% kernel spread under each Beta law on CKM, only as a sanity range check.
net = load_network_revised('CKM_Peoria');
rng(7, 'twister');
seeds = net.U(1:net.kP);
z = zeros(net.N, 1); z(net.S_neg) = -1; z(seeds) = 1;
mc = uint32(randi([1, intmax('int32')-1], 80, 1));
modes = {'Uniform','Beta05','Beta22','Beta25','Beta52','Deg04','Deg08'};
for i = 1:numel(modes)
    spec = set_cltm_threshold_spec(modes{i}, net);
    p = cltm_mc_eval(net.rp, net.ci, net.av, z, 1.0, mc);
    fprintf('mode=%s meanSpread=%.4f specMean=%.4f specVar=%.4f\n', ...
        modes{i}, mean(p), spec.mean, spec.variance);
end
set_cltm_threshold_spec('Uniform', net);

if maxAbs > 0
    error('Uniform threshold kernel does not match the original MEX.');
end
fprintf('uniform comparisons=%d maxAbs=%.3e\n', nCmp, maxAbs);
fprintf('=== STAGE 9 KERNEL VALIDATION COMPLETE ===\n');
diary off;
end
