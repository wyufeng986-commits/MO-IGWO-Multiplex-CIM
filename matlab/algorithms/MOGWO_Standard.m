function Archive = MOGWO_Standard(ObjFunc, N, k, SearchAgents_no, Max_iter, ArchiveSize, S_neg, out_deg, high_frac)
    % 标准的多目标灰狼优化算法 (MOGWO)
    % S_neg: 对手种子，解码时排除，保证 S_P ∩ S_N = ∅（与 MO-IGWO 一致）
    % out_deg, high_frac: optional degree-ranked cohort. high_frac = 0
    % keeps the uniform random-key initialization.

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

    GreyWolves = repmat(struct('Position', [], 'SeedSet', [], 'Cost', []), SearchAgents_no, 1);

    for i = 1:SearchAgents_no
        if i <= n_high
            rank_frac = (i - 1) / max(n_high - 1, 1);
            GreyWolves(i).Position = high_degree_position(N, k, out_deg, S_neg, rank_frac);
        elseif is_variable_k
            GreyWolves(i).Position = rand(1, N) * 0.6;
        else
            GreyWolves(i).Position = rand(1, N);
        end
        GreyWolves(i).SeedSet = decode_seeds(GreyWolves(i).Position, k, S_neg, is_variable_k);
        [f1, f2] = ObjFunc(GreyWolves(i).SeedSet);
        GreyWolves(i).Cost = [-f1; f2];
    end

    Archive = [];
    Archive = UpdateArchive(Archive, GreyWolves, ArchiveSize);

    try
    for iter = 1:Max_iter
        if fair_budget_stop('full')
            fprintf('Standard MOGWO stopped at the evaluation budget\n');
            break;
        end
        fprintf('Standard MOGWO Iteration %d / %d, Archive Size: %d\n', iter, Max_iter, numel(Archive));

        beta = 4;
        if numel(Archive) > 1
            Alpha = SelectLeader(Archive, beta);
            Archive_minus_Alpha = RemoveParticle(Archive, Alpha);
            if ~isempty(Archive_minus_Alpha)
                Beta = SelectLeader(Archive_minus_Alpha, beta);
            else
                Beta = Alpha;
            end
            Archive_minus_AB = RemoveParticle(Archive_minus_Alpha, Beta);
            if ~isempty(Archive_minus_AB)
                Delta = SelectLeader(Archive_minus_AB, beta);
            else
                Delta = Beta;
            end
        else
            Alpha = Archive(1);
            Beta = Archive(1);
            Delta = Archive(1);
        end

        a = 2 - iter * (2 / Max_iter);

        for i = 1:SearchAgents_no
            r1 = rand(1, N); r2 = rand(1, N);
            A1 = 2 * a * r1 - a; C1 = 2 * r2;
            D_alpha = abs(C1 .* Alpha.Position - GreyWolves(i).Position);
            X1 = Alpha.Position - A1 .* D_alpha;

            r1 = rand(1, N); r2 = rand(1, N);
            A2 = 2 * a * r1 - a; C2 = 2 * r2;
            D_beta = abs(C2 .* Beta.Position - GreyWolves(i).Position);
            X2 = Beta.Position - A2 .* D_beta;

            r1 = rand(1, N); r2 = rand(1, N);
            A3 = 2 * a * r1 - a; C3 = 2 * r2;
            D_delta = abs(C3 .* Delta.Position - GreyWolves(i).Position);
            X3 = Delta.Position - A3 .* D_delta;

            NewPos = (X1 + X2 + X3) / 3;
            NewPos = max(0, min(1, NewPos));
            GreyWolves(i).Position = NewPos;
            GreyWolves(i).SeedSet = decode_seeds(NewPos, k, S_neg, is_variable_k);
            [f1, f2] = ObjFunc(GreyWolves(i).SeedSet);
            GreyWolves(i).Cost = [-f1; f2];
        end

        Archive = UpdateArchive(Archive, GreyWolves, ArchiveSize);
    end
    catch ME
        if ~fair_is_budget(ME)
            rethrow(ME);
        end
        fprintf('Standard MOGWO stopped inside a generation at the evaluation cap\n');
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

function rep_new = RemoveParticle(rep, particle_to_remove)
    rep_new = rep;
    for i = 1:numel(rep)
        if isequal(rep(i).Position, particle_to_remove.Position)
            rep_new(i) = [];
            return;
        end
    end
end
