function initSets = make_shared_init_revised(net, popSize)
%MAKE_SHARED_INIT_REVISED  Cap-free stratified prior initialization (matching v4).
N = net.N; k = net.kP; A_eff = net.A_eff; out_deg = net.out_deg;
avail = net.U;
availMask = false(1, N); availMask(avail) = true;
conn = avail(out_deg(avail) > 0);
if numel(conn) < k, conn = avail; end

r0 = ones(1, N) + full(sum(A_eff(:, availMask), 2))';
r0(~availMask) = 0;
e0 = r0 ./ (out_deg(:)' + 1.0);
e0(~availMask) = 0;
rMax = max(r0(avail)); if rMax <= 0, rMax = 1; end
dMax = max(out_deg(avail)); if dMax <= 0, dMax = 1; end
rN = r0 / rMax; dN = out_deg(:)' / dMax;

initSets = zeros(popSize, k);
[~, oD] = sort(out_deg(avail), 'ascend'); initSets(1, :) = sort(avail(oD(1:k)));
[~, oR] = sort(r0(conn), 'descend');      initSets(2, :) = sort(conn(oR(1:k)));
[~, oE] = sort(e0(conn), 'descend');      initSets(3, :) = sort(conn(oE(1:k)));
nRem = popSize - 3;
nEff = floor(nRem / 3);
nSwp = floor(nRem / 3);
nUni = nRem - nEff - nSwp;
idx = 3;
for i = 1:nEff
    idx = idx + 1;
    initSets(idx, :) = sort(w_sample_local(avail, e0(avail) + 1e-6, k));
end
for i = 1:nSwp
    idx = idx + 1;
    lam = (i - 0.5) / max(1, nSwp);
    w = lam * rN(avail) + (1 - lam) * (1 - dN(avail)) + 1e-3;
    initSets(idx, :) = sort(w_sample_local(avail, w, k));
end
for i = 1:nUni
    idx = idx + 1;
    initSets(idx, :) = sort(conn(randperm(numel(conn), k)));
end
end

function chosen = w_sample_local(pool, weights, m)
if m >= numel(pool), chosen = pool(1:m); return; end
w = max(double(weights(:)), 1e-12);
keys = rand(numel(pool), 1) .^ (1.0 ./ w);
[~, ord] = sort(keys, 'descend');
chosen = pool(ord(1:m));
end
