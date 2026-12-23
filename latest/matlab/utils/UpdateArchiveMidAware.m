function Archive = UpdateArchiveMidAware(Archive, NewParticles, ArchiveSize, g2_lo, g2_hi, protect_mid)
    % UpdateArchiveMidAware 非支配档案 + 可选固定成本带 g2 保护截断

    if nargin < 6 || isempty(protect_mid), protect_mid = true; end

    if ~isempty(Archive)
        if isfield(Archive, 'GridIndex')
            Archive = rmfield(Archive, 'GridIndex');
        end
        if isfield(Archive, 'GridSubIndex')
            Archive = rmfield(Archive, 'GridSubIndex');
        end
    end

    Archive = normalize_archive_particles(Archive);
    NewParticles = normalize_archive_particles(NewParticles);

    Total = [Archive; NewParticles];
    if isempty(Total)
        Archive = [];
        return;
    end

    Costs = [Total.Cost];
    M = size(Costs, 2);
    flag = false(1, M);

    for i = 1:M
        for j = 1:M
            if i == j
                continue;
            end
            if Dominates(Costs(:, j), Costs(:, i))
                flag(i) = true;
                break;
            end
        end
    end

    Archive = Total(~flag);
    if isempty(Archive)
        return;
    end

    Costs = [Archive.Cost];
    nGrid = 12;
    alpha = 0.1;
    G = CreateHypercubes(Costs, nGrid, alpha);

    for i = 1:numel(Archive)
        [Archive(i).GridIndex, Archive(i).GridSubIndex] = GetGridIndex(Archive(i), G);
    end

    if numel(Archive) > ArchiveSize
        EXTRA = numel(Archive) - ArchiveSize;
        if protect_mid
            Archive = DeleteFromRepMidAware(Archive, EXTRA, 2.5, g2_lo, g2_hi, 0.35, 0.70);
        else
            Archive = DeleteFromRep(Archive, EXTRA, 2.5);
        end
    end
end

function dom = Dominates(x, y)
    dom = all(x <= y) && any(x < y);
end
