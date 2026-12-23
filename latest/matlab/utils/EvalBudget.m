classdef EvalBudget < handle
%EVALBUDGET  Shared competitive-linear-threshold evaluation counter.
    properties
        limit = 8000
        mainLimit = 8000
        count = 0
    end
    methods
        function tick(obj)
            obj.count = obj.count + 1;
        end
        function tf = exhausted(obj)
            tf = obj.count >= obj.limit;
        end
        function tf = mainExhausted(obj)
            tf = obj.count >= obj.mainLimit;
        end
    end
end
