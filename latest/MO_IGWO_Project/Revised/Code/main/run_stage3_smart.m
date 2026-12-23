function run_stage3_smart()
%RUN_STAGE3_SMART  Stage 3 CRN-paired main benchmark (30 runs, B=2000).
%   Runs MO_IGWO_v4, NSGA2, MOPSO, MOGWO, and MOEAD on the ten networks.
%   Single-process, resumable, zero parpool (safe on Windows).
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();
logFile = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised', 'Logs', 'stage3_main_benchmark.log');
diary(logFile);
fprintf('=== STAGE 3 CRN-PAIRED MAIN BENCHMARK START: %s ===\n', char(datetime('now')));
t0 = tic;

algs = {'MO_IGWO_v4','NSGA2','MOPSO','MOGWO','MOEAD'};
datasets = {'Dolphins','CSAarhus','CKM_Peoria','Oryctolagus','WS200','ER200','BA200','NetScience','CElegans','Plasmodium'};
run_main_benchmark(datasets, algs, 30, 2000);

fprintf('=== STAGE 3 COMPLETE in %.1f s (%.1f min) ===\n', toc(t0), toc(t0)/60);
diary off;
end
