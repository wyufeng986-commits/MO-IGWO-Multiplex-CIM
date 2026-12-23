function Archive = dedup_archive_by_objectives(Archive, tol)
%DEDUP_ARCHIVE_BY_OBJECTIVES  Keep one particle per near-identical (g1,g2).
if nargin < 2 || isempty(tol)
    tol = 1e-6;
end
if isempty(Archive) || numel(Archive) < 2
    return;
end
Archive = normalize_archive_particles(Archive);
Costs = [Archive.Cost];  % 2 x M
keys = round(Costs / max(tol, 1e-12));
[~, ia] = unique(keys', 'rows', 'stable');
Archive = Archive(ia);
end
