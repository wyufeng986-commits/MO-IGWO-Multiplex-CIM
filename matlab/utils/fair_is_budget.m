function tf = fair_is_budget(ME)
%FAIR_IS_BUDGET  True for the exception raised when the evaluation cap is hit.
tf = isa(ME, 'MException') && strcmp(ME.identifier, 'MOIM:BudgetExhausted');
end
