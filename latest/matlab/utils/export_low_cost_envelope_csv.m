function export_low_cost_envelope_csv(csv_path, all_archives, alg_fields, g2_caps)
%EXPORT_LOW_COST_ENVELOPE_CSV  Export cap-wise low-cost envelope to CSV for paper tables.
%
% For each algorithm archive and cap g2_cap, writes the maximum sigma_P^+ among
% non-dominated archive points with g2 <= g2_cap (equivalently minimum g1).

if nargin < 4 || isempty(g2_caps)
    g2_caps = 50:10:120;
end

mo_fields = alg_fields(ismember(alg_fields, {'MO_IGWO_v3', 'MOPSO', 'MOGWO'}));
fid = fopen(csv_path, 'w');
if fid < 0
    error('export_low_cost_envelope:CannotOpen', 'Cannot open %s', csv_path);
end

fprintf(fid, 'Algorithm');
for ci = 1:numel(g2_caps)
    fprintf(fid, ',g2_cap_%d', g2_caps(ci));
end
fprintf(fid, '\n');

for ai = 1:numel(mo_fields)
    field = mo_fields{ai};
    arch = all_archives.(field);
    if iscell(arch)
        arch = arch{1};
    end
    fprintf(fid, '%s', field);
    if isempty(arch)
        for ci = 1:numel(g2_caps)
            fprintf(fid, ',');
        end
        fprintf(fid, '\n');
        continue;
    end
    costs = [arch.Cost]';
    if size(costs, 2) ~= 2 && size(costs, 1) == 2
        costs = costs';
    end
    if isempty(costs)
        for ci = 1:numel(g2_caps)
            fprintf(fid, ',');
        end
        fprintf(fid, '\n');
        continue;
    end
    g1 = costs(:, 1);
    g2 = costs(:, 2);
    nd_mask = non_dominated_filter(costs);
    g1 = g1(nd_mask);
    g2 = g2(nd_mask);
    for ci = 1:numel(g2_caps)
        cap = g2_caps(ci);
        idx = find(g2 <= cap + 1e-9);
        if isempty(idx)
            fprintf(fid, ',');
        else
            best_g1 = min(g1(idx));
            fprintf(fid, ',%.6f', -best_g1);
        end
    end
    fprintf(fid, '\n');
end

fclose(fid);

end
