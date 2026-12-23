function rep_h=SelectLeader(rep,beta)
    if nargin<2
        beta=1;
    end

    [occ_cell_index occ_cell_member_count]=GetOccupiedCells(rep);
    
    % 1/N_i -> prefer less populated cells
    % We want to select a leader from a less crowded area
    % Probability P_i = c * (1/N_i)
    % But RouletteWheelSelection selects based on higher probability.
    % So we raise N_i to power -beta.
    
    p=occ_cell_member_count.^(-beta);
    p=p/sum(p);
    
    selected_cell_index=occ_cell_index(RouletteWheelSelection(p));
    if isempty(selected_cell_index)
        selected_cell_index = occ_cell_index(1);
    end
    
    GridIndices=[rep.GridIndex];
    
    selected_cell_members=find(GridIndices==selected_cell_index);
    
    n=numel(selected_cell_members);
    
    selected_memebr_index=randi([1 n]);
    
    h=selected_cell_members(selected_memebr_index);
    
    rep_h=rep(h);
end
