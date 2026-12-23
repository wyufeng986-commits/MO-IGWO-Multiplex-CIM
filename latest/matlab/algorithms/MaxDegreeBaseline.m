function [costs, influences, Solutions] = MaxDegreeBaseline(ObjFunc, degreeScores, availableNodes, ks)
    if nargin < 4 || isempty(ks)
        ks = 1;
    end
    if nargin < 3 || isempty(availableNodes)
        availableNodes = 1:numel(degreeScores);
    end
    if nargin < 2 || isempty(degreeScores)
        error('degreeScores is required.');
    end

    [~, sorted_idx] = sort(degreeScores(availableNodes), 'descend');
    sorted_nodes = availableNodes(sorted_idx);

    nK = numel(ks);
    costs = zeros(1, nK);
    influences = zeros(1, nK);
    Solutions = repmat(struct('SeedSet', [], 'Cost', []), 1, nK);

    for i = 1:nK
        k = ks(i);
        if k > numel(sorted_nodes)
            k = numel(sorted_nodes);
        end
        S = sorted_nodes(1:k);
        [f1, f2] = ObjFunc(S);
        costs(i) = f2;
        influences(i) = f1;
        Solutions(i).SeedSet = S(:);
        Solutions(i).Cost = [-f1; f2];
    end
end

