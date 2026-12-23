function time_stage9_matlab_kernel()
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();
net = load_network_revised('CKM_Peoria');
rng(1, 'twister');
seeds = net.U(1:net.kP);
z = zeros(net.N, 1); z(net.S_neg) = -1; z(seeds) = 1;
mc = uint32(randi([1, intmax('int32')-1], 20, 1));
t0 = tic;
[p, n] = cltm_mc_trace_mex(net.rp, net.ci, net.av, z, 1.0, mc);
tm = toc(t0);
fprintf('MEX 20 trials CKM: %.4f s, meanP=%.4f\n', tm, mean(p));

% MATLAB asynchronous kernel, same uniform thresholds from MATLAB rng,
% used only to estimate a compiler-free fallback cost.
t1 = tic;
pos = zeros(20, 1);
for m = 1:20
    rng(double(mc(m)), 'twister');
    th = rand(net.N, 1);
    pos(m) = local_async(net, z, th, double(mc(m)) + 17);
end
tb = toc(t1);
fprintf('MATLAB 20 trials CKM: %.4f s, meanP=%.4f\n', tb, mean(pos));
end

function pos = local_async(net, state0, th, shuffleSeed)
N = net.N;
state = state0;
active = state ~= 0;
inP = net.A_eff' * double(state == 1);
inN = net.A_eff' * double(state == -1);
rng(shuffleSeed, 'twister');
for sweep = 1:(N * 8)
    cand = find(~active);
    if isempty(cand), break; end
    cand = cand(randperm(numel(cand)));
    changed = false;
    for z = 1:numel(cand)
        c = cand(z);
        cp = inP(c) >= th(c);
        cn = inN(c) >= th(c);
        ns = 0;
        if cp && ~cn
            ns = 1;
        elseif ~cp && cn
            ns = -1;
        elseif cp && cn
            if inP(c) > inN(c)
                ns = 1;
            elseif inN(c) > inP(c)
                ns = -1;
            else
                ns = 2 * (rand() > 0.5) - 1;
            end
        end
        if ns == 0, continue; end
        state(c) = ns;
        active(c) = true;
        changed = true;
        if ns == 1
            inP = inP + net.A_eff(c, :)';
        else
            inN = inN + net.A_eff(c, :)';
        end
    end
    if ~changed, break; end
end
pos = sum(state == 1);
end
