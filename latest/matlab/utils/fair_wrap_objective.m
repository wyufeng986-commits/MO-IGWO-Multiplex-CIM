function wrapped = fair_wrap_objective(inner, budget)
%FAIR_WRAP_OBJECTIVE  Count one inner call as one search evaluation.
% The call that would exceed the cap does not run the propagation model.
wrapped = @call;
    function [f1, f2] = call(S_pos)
        if budget.count >= budget.limit
            throw(MException('MOIM:BudgetExhausted', ...
                'Stopped at %d competitive linear threshold evaluations.', budget.limit));
        end
        budget.tick();
        [f1, f2] = inner(S_pos);
    end
end
