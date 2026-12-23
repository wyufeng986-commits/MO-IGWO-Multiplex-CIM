function c = calculate_set_coverage(A_min, B_min)
%CALCULATE_SET_COVERAGE  C(A, B): fraction of B weakly dominated by A (minimization).
if isempty(B_min), c = NaN; return; end
if isempty(A_min), c = 0.0; return; end
tol = 1e-9;
cnt = 0;
for i = 1:size(B_min, 1)
    if any(A_min(:, 1) <= B_min(i, 1) + tol & A_min(:, 2) <= B_min(i, 2) + tol)
        cnt = cnt + 1;
    end
end
c = cnt / size(B_min, 1);
end
