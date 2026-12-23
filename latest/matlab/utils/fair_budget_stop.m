function tf = fair_budget_stop(mode)
%FAIR_BUDGET_STOP  True when the active fair budget says search should stop.
tf = false;
budget = fair_budget_state();
if isempty(budget)
    return;
end
if nargin < 1 || isempty(mode)
    mode = 'full';
end
switch lower(mode)
    case 'main'
        tf = budget.mainExhausted();
    case 'nsga'
        reserve = ismember(lower(strtrim(getenv('MOIM_FAIR_NSGA_RESERVE'))), {'1', 'true', 'yes'});
        tf = reserve && budget.mainExhausted();
    otherwise
        tf = budget.exhausted();
end
end
