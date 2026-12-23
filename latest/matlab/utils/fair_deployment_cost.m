function cost = fair_deployment_cost(A_ml, outDeg, layerW, mode)
%FAIR_DEPLOYMENT_COST  Deployment-cost vector used as g2.
mode = lower(strtrim(char(string(mode))));
outDeg = outDeg(:);
if isempty(mode) || strcmp(mode, 'out_degree')
    cost = outDeg;
    return;
end
if strcmp(mode, 'layer_weighted')
    cost = zeros(numel(outDeg), 1);
    for l = 1:numel(A_ml)
        cost = cost + layerW(l) * full(sum(spones(A_ml{l}), 2));
    end
    return;
end
if strcmp(mode, 'distinct')
    cost = (1:numel(outDeg))';
    return;
end
error('Fair:Cost', 'Unknown cost mode "%s".', mode);
end
