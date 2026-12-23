function [g2_lo, g2_hi, ratio_lo, ratio_hi] = ComputeCostBandBounds(N, ratio_lo, ratio_hi)
    % ComputeCostBandBounds 统一成本带: g2 ∈ [ratio_lo·N, ratio_hi·N]
    %
    % 用于主实验指标、推荐种子选解、MO-IGWO v3 中间带操作。

    if nargin < 1 || isempty(N)
        error('ComputeCostBandBounds:NeedN', 'Node count N is required.');
    end
    if nargin < 2 || isempty(ratio_lo), ratio_lo = 0.04; end
    if nargin < 3 || isempty(ratio_hi), ratio_hi = 0.10; end

    g2_lo = ratio_lo * N;
    g2_hi = ratio_hi * N;
end
