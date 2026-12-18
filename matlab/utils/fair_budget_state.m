function budget = fair_budget_state(budget)
%FAIR_BUDGET_STATE  Process-wide handle used by the fair-budget wrapper.
persistent stored
if nargin >= 1
    stored = budget;
end
budget = stored;
end
