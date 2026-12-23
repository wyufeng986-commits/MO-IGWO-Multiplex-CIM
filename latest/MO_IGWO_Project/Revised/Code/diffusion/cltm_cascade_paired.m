function out = cltm_cascade_paired(net, S_pos, th, useAsync, rngSeed)
%CLTM_CASCADE_PAIRED  One CLTM realization under multilayer and effective influence.
%   Both modes share thresholds, asynchronous visit order, tie-break draws,
%   negative seeds, and the progressive stopping rule. Influence is updated
%   either by summing layer contributions or by the pre-aggregated matrix.
if nargin < 4 || isempty(useAsync), useAsync = true; end
if nargin < 5 || isempty(rngSeed), rngSeed = 1; end

N = net.N;
state0 = zeros(N, 1);
state0(S_pos(:)) = 1;
state0(net.S_neg(:)) = -1;

[stM, ipM, inM] = run_one(net, state0, th, useAsync, rngSeed, 'multilayer');
[stE, ipE, inE] = run_one(net, state0, th, useAsync, rngSeed, 'effective');

out = struct();
out.state_ml = stM;
out.state_eff = stE;
out.n_mismatch = sum(stM ~= stE);
out.sigma_P_ml = sum(stM == 1);
out.sigma_P_eff = sum(stE == 1);
out.sigma_N_ml = sum(stM == -1);
out.sigma_N_eff = sum(stE == -1);
out.max_inf_err = max([abs(ipM - ipE); abs(inM - inE)]);
end

function [state, in_p, in_n] = run_one(net, state0, th, useAsync, rngSeed, mode)
N = net.N;
state = state0;
active = state ~= 0;
[in_p, in_n] = influence_from_state(net, state, mode);
rng(rngSeed, 'twister');
% Consume the same threshold stream index even though th is supplied, so
% subsequent shuffle/tie draws stay aligned with an independent caller.
rand(N, 1);

maxSweep = N * 8;
for sweep = 1:maxSweep
    cand = find(~active);
    if isempty(cand), break; end
    if useAsync
        cand = cand(randperm(numel(cand)));
        changed = false;
        for z = 1:numel(cand)
            c = cand(z);
            ns = decide_state(in_p(c), in_n(c), th(c));
            if ns == 0, continue; end
            state(c) = ns;
            active(c) = true;
            changed = true;
            [in_p, in_n] = add_activation(net, in_p, in_n, c, ns, mode);
        end
        if ~changed, break; end
    else
        newPos = [];
        newNeg = [];
        for z = 1:numel(cand)
            c = cand(z);
            ns = decide_state(in_p(c), in_n(c), th(c));
            if ns == 1
                newPos(end+1) = c; %#ok<AGROW>
            elseif ns == -1
                newNeg(end+1) = c; %#ok<AGROW>
            end
        end
        if isempty(newPos) && isempty(newNeg), break; end
        for k = 1:numel(newPos)
            c = newPos(k);
            state(c) = 1; active(c) = true;
            [in_p, in_n] = add_activation(net, in_p, in_n, c, 1, mode);
        end
        for k = 1:numel(newNeg)
            c = newNeg(k);
            state(c) = -1; active(c) = true;
            [in_p, in_n] = add_activation(net, in_p, in_n, c, -1, mode);
        end
    end
end
end

function ns = decide_state(in_p, in_n, th)
cross_p = in_p >= th;
cross_n = in_n >= th;
if cross_p && ~cross_n
    ns = 1;
elseif ~cross_p && cross_n
    ns = -1;
elseif cross_p && cross_n
    d = in_p - in_n;
    if d > 0
        ns = 1;
    elseif d < 0
        ns = -1;
    else
        ns = (rand > 0.5) * 2 - 1; % +1 or -1
    end
else
    ns = 0;
end
end

function [in_p, in_n] = influence_from_state(net, state, mode)
N = net.N;
in_p = zeros(N, 1);
in_n = zeros(N, 1);
pos = find(state == 1);
neg = find(state == -1);
for i = 1:numel(pos)
    [in_p, in_n] = add_activation(net, in_p, in_n, pos(i), 1, mode);
end
for i = 1:numel(neg)
    [in_p, in_n] = add_activation(net, in_p, in_n, neg(i), -1, mode);
end
end

function [in_p, in_n] = add_activation(net, in_p, in_n, node, ns, mode)
if strcmp(mode, 'effective')
    row = net.A_eff(node, :);
    if ns == 1
        in_p = in_p + row';
    else
        in_n = in_n + row';
    end
else
    acc = zeros(net.N, 1);
    for l = 1:net.L
        acc = acc + net.w_l(l) * net.A_ml{l}(node, :)';
    end
    if ns == 1
        in_p = in_p + acc;
    else
        in_n = in_n + acc;
    end
end
end
