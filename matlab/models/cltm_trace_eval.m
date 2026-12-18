function info = cltm_trace_eval(A_ml, seeds, S_neg, g2_cost, mcSeeds, cltmOpts)
%CLTM_TRACE_EVAL  One budgeted CLTM evaluation plus seed credit and frontier.
% mcSeeds fixes the thresholds. The activation counts use the same draws as
% cltm_mc_mex; credit and frontier are bookkeeping from those trials.
if ~iscell(A_ml)
    A_list = {A_ml};
else
    A_list = A_ml;
end
L = numel(A_list);
N = size(A_list{1}, 1);
if isfield(cltmOpts, 'layerWeights') && ~isempty(cltmOpts.layerWeights)
    w = cltmOpts.layerWeights(:)';
    w = w / sum(w);
else
    w = ones(1, L) / L;
end
A_eff = w(1) * A_list{1};
for l = 2:L
    A_eff = A_eff + w(l) * A_list{l};
end
[rp, ci, av] = trace_sparse_to_csr(A_eff);
seed_state = zeros(N, 1);
seed_state(seeds(:)) = 1;
seed_state(S_neg(:)) = -1;
useAsync = 1;
if isfield(cltmOpts, 'useAsync') && ~isempty(cltmOpts.useAsync)
    useAsync = double(cltmOpts.useAsync);
end
mcSeeds = uint32(mcSeeds(:));
[pos, ~, credit, frontier] = cltm_mc_trace_mex(rp, ci, av, seed_state, useAsync, mcSeeds);
info = struct();
info.seeds = seeds(:)';
info.f1 = mean(pos);
info.f2 = sum(g2_cost(info.seeds));
info.Cost = [-info.f1; info.f2];
info.credit = credit(:)';
info.frontier = frontier(:)';
info.mcSeeds = mcSeeds;
end

function [rp, ci, av] = trace_sparse_to_csr(A)
n = size(A, 1);
[r, c, v] = find(A);
if isempty(r)
    rp = zeros(n + 1, 1, 'int32');
    ci = zeros(0, 1, 'int32');
    av = zeros(0, 1);
    return;
end
[r, ord] = sort(r);
c = c(ord);
v = v(ord);
rp = zeros(n + 1, 1, 'int32');
rp(2:end) = int32(accumarray(r, 1, [n, 1]));
rp = int32(cumsum(double(rp)));
ci = int32(c - 1);
av = v;
end
