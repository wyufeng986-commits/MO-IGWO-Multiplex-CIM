addpath(fullfile(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))), 'MO_IGWO_Project', 'Revised', 'Code', 'utilities'));
addpath(fullfile(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))), 'matlab', 'utils'));
outDir = fullfile(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))), 'MO_IGWO_Project', 'Revised', 'Manuscript', 'generated');
names = {'CKM_Peoria','CElegans','Oryctolagus','Plasmodium'};
fid = fopen(fullfile(outDir, 'centrality_directed.csv'), 'w');
fprintf(fid, 'dataset,method,top10\n');
for di = 1:numel(names)
    net = load_network_revised(names{di});
    G = digraph(net.A_eff);
    N = net.N;
    scores = cell(1, 5);
    scores{1} = double(net.out_deg(:));
    scores{2} = centrality(G, 'outcloseness');
    scores{3} = centrality(G, 'betweenness');
    scores{4} = centrality(G, 'pagerank');
    M = spones(net.A_eff + net.A_eff');
    M(1:N+1:end) = 0;
    scores{5} = local_kshell_stage10(M);
    labels = {'DC','CC','BC','PageRank','K-shell'};
    avail = true(N, 1);
    avail(net.S_neg) = false;
    fprintf('%s arcs=%s loops=%s neg=%s\n', names{di}, mat2str(net.nnz_per_layer), mat2str(net.self_loops_removed), mat2str(net.S_neg));
    for i = 1:5
        sc = scores{i}(:);
        sc(~avail) = -inf;
        [~, ord] = sortrows([-sc, (1:N)']);
        top = ord(1:10)';
        fprintf(fid, '%s,%s,%s\n', names{di}, labels{i}, strjoin(string(top), ';'));
        fprintf('  %s: %s\n', labels{i}, strjoin(string(top), ';'));
    end
end
fclose(fid);

function ks = local_kshell_stage10(A)
N = size(A, 1);
M = spones(A + A'); M(1:N+1:end) = 0;
deg = full(sum(M, 2));
ks = zeros(N, 1);
rem = true(N, 1);
cur = 0;
while any(rem)
    idx = find(rem);
    cur = max(cur, min(deg(idx)));
    changed = true;
    while changed
        changed = false;
        drop = find(rem & deg <= cur);
        if ~isempty(drop)
            changed = true;
            rem(drop) = false;
            ks(drop) = cur;
            for d = drop'
                nb = find(M(d, :) & rem');
                deg(nb) = deg(nb) - 1;
            end
        end
    end
end
end
