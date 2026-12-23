function net = load_network_revised(dsName, koRatio)
%LOAD_NETWORK_REVISED  Load benchmark multiplex with strict self-loop removal.
%   Returns struct with A_ml, A_eff, w_l, rp, ci, av, out_deg, N, L, kP, kN,
%   S_neg, U, C_min, C_max, nnz_per_layer, self_loops_removed, convention.

if nargin < 2 || isempty(koRatio), koRatio = 1.0; end
projDir = fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))));
matDir  = fullfile(projDir, 'matlab');

if strcmp(dsName, 'CKM_Peoria') || strcmp(dsName, 'CKM-Peoria')
    edgeFile = fullfile(projDir, 'dataset', 'CKM_Peoria_Multiplex_Social', 'CKM_Peoria_multiplex.edges');
    raw = load(edgeFile);
    N = 117; L = 3;
    A_raw = cell(L, 1);
    sl_rem = zeros(1, L);
    for l = 1:L
        sub = raw(raw(:, 1) == l, :);
        u = sub(:, 3); v = sub(:, 2); % reverse nomination: advisor u -> advisee v
        sl_rem(l) = sum(u == v);
        keep = (u ~= v) & (u >= 1) & (u <= N) & (v >= 1) & (v <= N);
        A_raw{l} = spones(sparse(u(keep), v(keep), 1, N, N));
    end
    conv = 'reversed_nomination_edges';
else
    map = containers.Map( ...
        {'Dolphins','NetScience','WS200','ER200','BA200','CSAarhus','CS-Aarhus','Oryctolagus','CElegans','Plasmodium'}, ...
        {fullfile('dataset','algperf','Dolphins','Dolphins_adj.mat'), ...
         fullfile('dataset','algperf','NetScience','NetScience_adj.mat'), ...
         fullfile('dataset','algperf','WS200','WS200_adj.mat'), ...
         fullfile('dataset','algperf','ER200','ER200_adj.mat'), ...
         fullfile('dataset','algperf','BA200','BA200_adj.mat'), ...
         fullfile('dataset','CSAarhus_Multiplex_Social','CSAarhus_social_adj.mat'), ...
         fullfile('dataset','CSAarhus_Multiplex_Social','CSAarhus_social_adj.mat'), ...
         fullfile('dataset','Oryctolagus_Multiplex_Genetic','Oryctolagus_genetic_adj.mat'), ...
         fullfile('dataset','CElegans_Multiplex_Neuronal','CElegans_neuronal_adj.mat'), ...
         fullfile('dataset','Plasmodium_Multiplex_Genetic','Plasmodium_genetic_adj.mat')});
    if ~isKey(map, dsName)
        error('load_network_revised:UnknownDataset', 'Unknown dataset: %s', dsName);
    end
    data = load(fullfile(matDir, map(dsName)));
    if isfield(data, 'A_cells'), A_raw = data.A_cells;
    elseif isfield(data, 'A_cell'), A_raw = data.A_cell;
    else, A_raw = data.A; end
    if ~isfield(data, 'adjacencyConvention') || strcmp(string(data.adjacencyConvention), 'legacy_target_to_source')
        for l = 1:numel(A_raw), A_raw{l} = A_raw{l}'; end
        conv = 'legacy_target_to_source_transposed';
    else
        conv = 'source_to_target';
    end
    L = numel(A_raw);
    N = size(A_raw{1}, 1);
    sl_rem = zeros(1, L);
end

A_ml = cell(L, 1);
out_deg = zeros(N, 1);
ec = zeros(1, L);
for l = 1:L
    Al = spones(sparse(double(A_raw{l})));
    if ~strcmp(conv, 'reversed_nomination_edges')
        sl_rem(l) = nnz(diag(Al));
        Al(1:N+1:end) = 0; % STRICT self-loop removal
        Al = sparse(Al);
    end
    cs = full(sum(Al, 1));
    nz = cs > 1;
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

kP = max(1, round(0.05 * N));
kN = max(1, min(N - kP, round(koRatio * kP)));
[~, ord] = sort(out_deg, 'descend');
S_neg = sort(ord(1:kN)');
U = setdiff(1:N, S_neg, 'stable');

u_deg = sort(out_deg(U), 'ascend');
C_min = sum(u_deg(1:kP));
C_max = sum(u_deg(end-kP+1:end));

net.name = dsName;
net.N = N;
net.L = L;
net.A_ml = A_ml;
net.A_eff = A_eff;
net.w_l = w_l;
net.rp = rp;
net.ci = ci;
net.av = av;
net.out_deg = out_deg(:);
net.kP = kP;
net.kN = kN;
net.S_neg = S_neg;
net.U = U;
net.C_min = C_min;
net.C_max = C_max;
net.nnz_per_layer = ec;
net.self_loops_removed = sl_rem;
net.convention = conv;
end
