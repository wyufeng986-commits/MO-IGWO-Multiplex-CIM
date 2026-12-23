function fair_write_reeval(runDir, archives, A_ml, S_neg, out_degrees, cltmOpts, useParallel)
%FAIR_WRITE_REEVAL  Re-score every stored archive with one shared threshold set.
reevalMC = str2double(strtrim(getenv('MOIM_FAIR_REEVAL_MC')));
if isnan(reevalMC) || reevalMC < 1
    reevalMC = 1000;
end
reevalMC = round(reevalMC);
seedMat = strtrim(getenv('MOIM_FAIR_REEVAL_SEED_MAT'));
if ~isempty(seedMat) && isfile(seedMat)
    loaded = load(seedMat, 'mcSeeds', 'reevalMC');
    mcSeeds = uint32(loaded.mcSeeds(:));
    if isfield(loaded, 'reevalMC') && ~isempty(loaded.reevalMC)
        reevalMC = round(double(loaded.reevalMC));
    end
    if numel(mcSeeds) ~= reevalMC
        error('FairReeval:SeedLength', 'Seed file %s does not match MC=%d.', seedMat, reevalMC);
    end
    fprintf('Reusing re-evaluation seeds from %s\n', seedMat);
else
    mcSeeds = uint32(randi([1, intmax('int32') - 1], reevalMC, 1));
end
opts = cltmOpts;
opts.mcSeeds = mcSeeds;
names = fieldnames(archives);
fid = fopen(fullfile(runDir, 'fair_points.csv'), 'w');
if fid < 0
    error('FairReeval:Open', 'Cannot write %s', runDir);
end
cleaner = onCleanup(@() fclose(fid)); %#ok<NASGU>
fprintf(fid, 'algorithm,point,spread,g2\n');
for ni = 1:numel(names)
    name = names{ni};
    bundle = archives.(name);
    if isempty(bundle)
        continue;
    end
    if iscell(bundle)
        arch = bundle{1};
    else
        arch = bundle;
    end
    for p = 1:numel(arch)
        seeds = arch(p).SeedSet(:)';
        [spread, ~] = CLTM_propagation(A_ml, seeds, S_neg, reevalMC, useParallel, opts);
        g2 = sum(out_degrees(seeds));
        fprintf(fid, '%s,%d,%.10g,%.10g\n', name, p, spread, g2);
    end
end
save(fullfile(runDir, 'fair_reeval_seeds.mat'), 'mcSeeds', 'reevalMC');
fprintf('Re-evaluated archives with %d shared trials -> %s\n', reevalMC, runDir);
end
