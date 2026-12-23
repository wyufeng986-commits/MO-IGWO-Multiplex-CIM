function rep_h = SelectLeaderFromBand(rep, g2_lo, g2_hi, beta)
    % SelectLeaderFromBand 从固定成本带 g2∈[g2_lo,g2_hi] 内选取 Leader

    if nargin < 4 || isempty(beta), beta = 3; end

    if isempty(rep)
        error('SelectLeaderFromBand:EmptyArchive', 'Archive is empty.');
    end

    costs = [rep.Cost];
    g2 = costs(2, :);
    band_idx = find(g2 >= g2_lo & g2 <= g2_hi);

    if isempty(band_idx)
        rep_h = SelectLeader(rep, beta);
        return;
    end

    band_rep = rep(band_idx);
    if numel(band_rep) == 1
        rep_h = band_rep(1);
        return;
    end

    rep_h = SelectLeader(band_rep, beta);
end
