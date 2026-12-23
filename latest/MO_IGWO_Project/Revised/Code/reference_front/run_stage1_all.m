function run_stage1_all()
%RUN_STAGE1_ALL  Execute Stage 1: unit tests, exact PF enumeration (Dolphins,
%                CSAarhus), and independent empirical reference fronts (8 nets).
setup_revised_paths();
outDir = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised');
logFile = fullfile(outDir, 'Logs', 'stage1_eval_refactor.log');
if isfile(logFile), delete(logFile); end
diary(logFile);

fprintf('=== STAGE 1: EVALUATION SYSTEM REFACTOR ===\n');
fprintf('Start: %s\n', char(datetime('now')));
tAll = tic;

% 1. Unit tests
test_metrics_unit();

% 2. Serial execution (fast compiled MEX, avoids parpool JVM hang on Windows)

% 3. Exact Pareto enumeration on small graphs
rDol = exact_pareto_enumeration('Dolphins', 1000, 20269901);
rCS  = exact_pareto_enumeration('CSAarhus', 1000, 20269901);

% 4. Independent high-budget empirical reference fronts on the other 8 graphs
medLarge = {'CKM_Peoria','Oryctolagus','WS200','ER200','BA200','NetScience','CElegans','Plasmodium'};
refs = cell(numel(medLarge), 1);
for i = 1:numel(medLarge)
    refs{i} = build_reference_front(medLarge{i}, 6000, 3, 200, 1000, 20268800);
end

% 5. Summary table of all 10 reference fronts
allRefs = [{rDol; rCS}; refs];
rows = cell(numel(allRefs), 9);
for i = 1:numel(allRefs)
    rd = allRefs{i};
    rows(i, :) = {rd.dataset, rd.type, rd.N, rd.kP, rd.C_min, rd.C_max, ...
        size(rd.F_min, 1), rd.hv_fixed, max(rd.sigma_P)};
end
Tsum = cell2table(rows, 'VariableNames', ...
    {'dataset','ref_type','N','kP','C_min','C_max','ref_size','hv_fixed','max_sigma_P'});
writetable(Tsum, fullfile(outDir, 'Tables', 'stage1_reference_fronts_summary.csv'));
disp(Tsum);

fprintf('=== STAGE 1 COMPLETE in %.1f s (%.1f min) ===\n', toc(tAll), toc(tAll)/60);
diary off;
end
