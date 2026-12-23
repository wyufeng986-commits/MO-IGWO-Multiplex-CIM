function test_metrics_unit()
%TEST_METRICS_UNIT  Comprehensive unit tests for Stage 1 metrics, normalization,
%                   self-loop removal, and multilayer-vs-effective equivalence.
fprintf('=== STAGE 1 UNIT TESTS ===\n');

% 1. Exact HV rectangle tests
hv0 = calculate_HV(zeros(0, 2), [1.05, 1.05]);
assert(hv0 == 0, 'Empty front HV must be 0');
hv1 = calculate_HV([0.0, 0.0], [1.05, 1.05]);
assert(abs(hv1 - 1.05^2) < 1e-12, 'Ideal point HV mismatch');
hv2 = calculate_HV([0.2, 0.5; 0.5, 0.2], [1.0, 1.0]);
% Expected: (1-0.2)*(1-0.5) + (1-0.5)*(0.5-0.2) = 0.4 + 0.15 = 0.55
assert(abs(hv2 - 0.55) < 1e-12, 'Two-point HV mismatch: %.12f', hv2);
% Dominated point must not change HV
hv2d = calculate_HV([0.2, 0.5; 0.5, 0.2; 0.8, 0.8], [1.0, 1.0]);
assert(abs(hv2d - 0.55) < 1e-12, 'Dominated point altered HV');
fprintf('  [PASS] 1. HV exact geometry & dominated-point invariance\n');

% 2. IGD, IGD+, GD, GD+, Spacing, SetCoverage
P = [0.0, 1.0; 0.5, 0.5; 1.0, 0.0];
assert(calculate_IGD(P, P) == 0, 'IGD(P,P) must be 0');
assert(calculate_IGDplus(P, P) == 0, 'IGD+(P,P) must be 0');
assert(calculate_GD(P, P) == 0, 'GD(P,P) must be 0');
assert(abs(calculate_spacing(P)) < 1e-12, 'Equidistant spacing must be 0');
A = [0.2, 1.0; 0.6, 0.6];
assert(calculate_IGDplus(A, P) <= calculate_IGD(A, P) + 1e-12, 'IGD+ must be <= IGD');
assert(abs(calculate_set_coverage(P, P) - 1.0) < 1e-12, 'C(P,P) must be 1');
assert(abs(calculate_set_coverage([0.9, 0.9], [0.1, 0.1])) < 1e-12, 'Dominated C must be 0');
fprintf('  [PASS] 2. IGD/IGD+/GD/GD+/Spacing/SetCoverage identities\n');

% 3. Fixed theoretical normalization + degenerate C_min == C_max
Fn = normalize_objectives([-10, 5; -20, 15], 100, 5, 25);
assert(abs(Fn(1,1) - 0.90) < 1e-12 && abs(Fn(1,2) - 0.0) < 1e-12);
assert(abs(Fn(2,1) - 0.80) < 1e-12 && abs(Fn(2,2) - 0.5) < 1e-12);
Fdeg = normalize_objectives([-50, 10], 100, 10, 10);
assert(abs(Fdeg(1,2)) < 1e-12, 'Degenerate C_min==C_max must map f2 to 0');
threw = false;
try
    normalize_objectives([-101, 5], 100, 5, 25);
catch
    threw = true;
end
assert(threw, 'Out-of-bounds spread must throw error');
fprintf('  [PASS] 3. Fixed normalization bounds & degenerate handling\n');

% 4. Strict self-loop removal across ALL 10 datasets
dsAll = {'Dolphins','CSAarhus','CKM_Peoria','Oryctolagus','WS200','ER200','BA200','NetScience','CElegans','Plasmodium'};
for i = 1:numel(dsAll)
    net = load_network_revised(dsAll{i});
    assert(nnz(diag(net.A_eff)) == 0, 'Self-loop remained in %s', dsAll{i});
    assert(max(full(sum(net.A_eff, 1))) <= 1.0 + 1e-12, 'Col sum > 1 in %s', dsAll{i});
    assert(abs(sum(net.w_l) - 1.0) < 1e-12, 'Weights do not sum to 1 in %s', dsAll{i});
    assert(numel(net.U) == net.N - net.kN && isempty(intersect(net.U, net.S_neg)));
    assert(net.C_min <= net.C_max);
    if any(net.self_loops_removed > 0)
        fprintf('         Stripped self-loops in %-11s: %s (new nnz=%s, Cmin=%d, Cmax=%d)\n', ...
            dsAll{i}, mat2str(net.self_loops_removed), mat2str(net.nnz_per_layer), net.C_min, net.C_max);
    end
end
fprintf('  [PASS] 4. All 10 datasets loop-free, column-normalized, valid bounds\n');

% 5. Multilayer-vs-effective mathematical equivalence (Sec. 9.2 of task spec)
net = load_network_revised('CElegans');
rng(123, 'twister');
state = randi([-1, 1], net.N, 1);
Ip_ml = zeros(1, net.N); In_ml = zeros(1, net.N);
for l = 1:net.L
    Ip_ml = Ip_ml + net.w_l(l) * (double(state == 1)' * net.A_ml{l});
    In_ml = In_ml + net.w_l(l) * (double(state == -1)' * net.A_ml{l});
end
Ip_eff = double(state == 1)' * net.A_eff;
In_eff = double(state == -1)' * net.A_eff;
err_ml = max([abs(Ip_ml - Ip_eff), abs(In_ml - In_eff)]);
assert(err_ml < 1e-14, 'Multilayer vs effective mismatch: %.2e', err_ml);
fprintf('  [PASS] 5. Multilayer-vs-effective incoming influence equivalence (max err=%.2e)\n', err_ml);

fprintf('=== ALL STAGE 1 UNIT TESTS PASSED ===\n');
end
