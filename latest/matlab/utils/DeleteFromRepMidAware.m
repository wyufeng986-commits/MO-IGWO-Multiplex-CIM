function rep = DeleteFromRepMidAware(rep, EXTRA, gamma, g2_lo, g2_hi, singleton_scale, band_scale)
    % DeleteFromRepMidAware 档案截断：删除拥挤区，轻度保护固定成本带内稀疏解
    %
    % g2_lo / g2_hi: 绝对成本带 (如 0.04N, 0.10N)
    % singleton_scale / band_scale: 越小越难删除 (默认 0.35 / 0.70)

    if nargin < 3 || isempty(gamma), gamma = 2; end
    if nargin < 6 || isempty(singleton_scale), singleton_scale = 0.35; end
    if nargin < 7 || isempty(band_scale), band_scale = 0.70; end

    costs = [rep.Cost];
    g2_all = costs(2, :);

    for k = 1:EXTRA
        [occ_cell_index, occ_cell_member_count] = GetOccupiedCells(rep);
        GridIndices = [rep.GridIndex];

        weights = zeros(size(occ_cell_index));
        for ci = 1:numel(occ_cell_index)
            members = find(GridIndices == occ_cell_index(ci));
            cell_g2 = mean(g2_all(members));
            in_mid = (cell_g2 >= g2_lo) && (cell_g2 <= g2_hi);
            singleton = numel(members) == 1;

            w = occ_cell_member_count(ci)^gamma;
            if in_mid && singleton
                w = w * singleton_scale;
            elseif in_mid
                w = w * band_scale;
            end
            weights(ci) = w;
        end

        if sum(weights) <= 0
            weights = occ_cell_member_count.^gamma;
        end
        p = weights / sum(weights);

        selected_cell_index = occ_cell_index(RouletteWheelSelection(p));
        selected_cell_members = find(GridIndices == selected_cell_index);
        selected_member_index = randi([1, numel(selected_cell_members)]);
        j = selected_cell_members(selected_member_index);
        rep(j) = [];
    end
end
