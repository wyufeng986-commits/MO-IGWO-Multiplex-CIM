function [costs, influences, Solutions] = RandomBaseline(ObjFunc, N, availableNodes, ks, numRuns, rngSeed)
    if nargin < 6
        rngSeed = [];
    end
    if nargin < 5 || isempty(numRuns)
        numRuns = 10;
    end
    if nargin < 4 || isempty(ks)
        ks = 1;
    end
    if nargin < 3 || isempty(availableNodes)
        availableNodes = 1:N;
    end
    if nargin < 2 || isempty(N)
        N = max(availableNodes);
    end

    if ~isempty(rngSeed)
        rng(rngSeed);
    end

    nK = numel(ks);
    costs = zeros(1, nK);
    influences = zeros(1, nK);
    Solutions = repmat(struct('SeedSet', [], 'Cost', []), 1, nK);

    for i = 1:nK
        k = ks(i);
        if k > numel(availableNodes)
            k = numel(availableNodes);
        end

        run_costs = zeros(1, numRuns);
        run_infs = zeros(1, numRuns);
        bestCost = [];
        bestSeedSet = [];

        for r = 1:numRuns
            idx = randperm(numel(availableNodes), k);
            S = availableNodes(idx);
            [f1, f2] = ObjFunc(S);
            run_costs(r) = f2;
            run_infs(r) = f1;

            thisCost = [-f1; f2];
            if isempty(bestCost) || dominates(thisCost, bestCost)
                bestCost = thisCost;
                bestSeedSet = S(:);
            end
        end

        costs(i) = mean(run_costs);
        influences(i) = mean(run_infs);
        Solutions(i).SeedSet = bestSeedSet;
        Solutions(i).Cost = bestCost;
    end
end

function dom = dominates(x, y)
    dom = all(x <= y) && any(x < y);
end

