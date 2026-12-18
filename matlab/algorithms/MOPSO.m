function Archive = MOPSO(ObjFunc, N, k, SearchAgents_no, Max_iter, ArchiveSize, S_neg, out_deg, high_frac)
    % 多目标粒子群优化算法 (MOPSO)
    % S_neg: 对手种子，解码时排除，保证 S_P ∩ S_N = ∅（与 MO-IGWO 一致）
    % out_deg, high_frac: optional degree-ranked cohort so the search can
    % enter the high-cost tail. high_frac = 0 keeps the uniform random keys.

    is_variable_k = isempty(k);
    if nargin < 7 || isempty(S_neg)
        S_neg = [];
    end
    if nargin < 9 || isempty(high_frac)
        high_frac = 0;
    end
    S_neg = unique(S_neg(:)');
    n_high = 0;
    if high_frac > 0 && nargin >= 8 && ~isempty(out_deg) && ~is_variable_k
        n_high = max(0, floor(SearchAgents_no * high_frac));
    end

    Particles = repmat(struct('Position', [], 'Velocity', [], 'SeedSet', [], 'Cost', [], 'Best', []), SearchAgents_no, 1);

    for i = 1:SearchAgents_no
        if i <= n_high
            rank_frac = (i - 1) / max(n_high - 1, 1);
            Particles(i).Position = high_degree_position(N, k, out_deg, S_neg, rank_frac);
        elseif is_variable_k
            Particles(i).Position = rand(1, N) * 0.6;
        else
            Particles(i).Position = rand(1, N);
        end
        Particles(i).Velocity = zeros(1, N);
        Particles(i).SeedSet = decode_seeds(Particles(i).Position, k, S_neg, is_variable_k);
        [f1, f2] = ObjFunc(Particles(i).SeedSet);
        Particles(i).Cost = [-f1; f2];
        Particles(i).Best.Position = Particles(i).Position;
        Particles(i).Best.Cost = Particles(i).Cost;
    end

    Archive = [];
    Archive = UpdateArchive(Archive, Particles, ArchiveSize);

    w = 0.5;
    c1 = 1.5;
    c2 = 1.5;

    try
    for iter = 1:Max_iter
        if fair_budget_stop('full')
            fprintf('MOPSO stopped at the evaluation budget\n');
            break;
        end
        fprintf('MOPSO Iteration %d / %d, Archive Size: %d\n', iter, Max_iter, numel(Archive));

        if numel(Archive) > 1
            Leader = SelectLeader(Archive, 4);
        else
            Leader = Archive(1);
        end

        for i = 1:SearchAgents_no
            Particles(i).Velocity = w * Particles(i).Velocity ...
                + c1 * rand(1, N) .* (Particles(i).Best.Position - Particles(i).Position) ...
                + c2 * rand(1, N) .* (Leader.Position - Particles(i).Position);
            Particles(i).Position = Particles(i).Position + Particles(i).Velocity;
            Particles(i).Position = max(0, min(1, Particles(i).Position));
            Particles(i).SeedSet = decode_seeds(Particles(i).Position, k, S_neg, is_variable_k);
            [f1, f2] = ObjFunc(Particles(i).SeedSet);
            Particles(i).Cost = [-f1; f2];

            if dominates(Particles(i).Cost, Particles(i).Best.Cost)
                Particles(i).Best.Position = Particles(i).Position;
                Particles(i).Best.Cost = Particles(i).Cost;
            elseif ~dominates(Particles(i).Best.Cost, Particles(i).Cost)
                if rand() < 0.5
                    Particles(i).Best.Position = Particles(i).Position;
                    Particles(i).Best.Cost = Particles(i).Cost;
                end
            end
        end

        Archive = UpdateArchive(Archive, Particles, ArchiveSize);
    end
    catch ME
        if ~fair_is_budget(ME)
            rethrow(ME);
        end
        fprintf('MOPSO stopped inside a generation at the evaluation cap\n');
    end
end

function S = decode_seeds(pos, k, S_neg, is_variable_k)
    pos = pos(:)';
    if ~isempty(S_neg)
        pos(S_neg) = -inf;
    end
    if is_variable_k
        S = find(pos > 0.5);
        if isempty(S)
            [~, mx] = max(pos);
            S = mx;
        end
    else
        [~, sort_idx] = sort(pos, 'descend');
        sort_idx = sort_idx(isfinite(pos(sort_idx)));
        S = sort_idx(1:min(k, numel(sort_idx)));
    end
    S = S(:)';
end

function dom = dominates(x, y)
    dom = all(x <= y) && any(x < y);
end
