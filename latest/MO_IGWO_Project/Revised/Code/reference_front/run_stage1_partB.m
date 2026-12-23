function run_stage1_partB()
%RUN_STAGE1_PARTB  Build independent empirical reference fronts for the 8 medium/large nets.
addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'utilities'));
setup_revised_paths();
logFile = fullfile(fileparts(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))), 'MO_IGWO_Project', 'Revised', 'Logs', 'stage1_partB.log');
diary(logFile);
fprintf('=== STAGE 1 PART B START: %s ===\n', char(datetime('now')));
dsList = {'CKM_Peoria','Oryctolagus','WS200','ER200','BA200','NetScience','CElegans','Plasmodium'};
for i = 1:numel(dsList)
    try
        build_reference_front(dsList{i}, 6000, 3, 200, 1000, 20268800);
    catch ME
        fprintf('[ERROR] %s: %s\n', dsList{i}, getReport(ME));
    end
end
fprintf('=== STAGE 1 PART B DONE: %s ===\n', char(datetime('now')));
diary off;
end
