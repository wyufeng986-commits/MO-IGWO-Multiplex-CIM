function spec = set_cltm_threshold_spec(modeName, net)
%SET_CLTM_THRESHOLD_SPEC  Install the Stage 9 threshold distribution.
%   modeName is Uniform, Beta05, Beta22, Beta25, Beta52, Deg04, or Deg08.

if nargin < 1 || isempty(modeName)
    modeName = 'Uniform';
end
modeName = char(modeName);

spec = struct('name', modeName, 'mode', 0, 'p1', 1.0, 'p2', 1.0, ...
    'dhat', [], 'mean', 0.5, 'variance', 1.0/12.0, ...
    'degree_kind', 'none', 'lambda', 0.0);

switch modeName
    case 'Uniform'
        spec.mode = 0;
    case 'Beta05'
        spec.mode = 1; spec.p1 = 0.5; spec.p2 = 0.5;
    case 'Beta22'
        spec.mode = 1; spec.p1 = 2.0; spec.p2 = 2.0;
    case 'Beta25'
        spec.mode = 1; spec.p1 = 2.0; spec.p2 = 5.0;
    case 'Beta52'
        spec.mode = 1; spec.p1 = 5.0; spec.p2 = 2.0;
    case 'Deg04'
        spec.mode = 2; spec.p1 = 0.4; spec.lambda = 0.4;
    case 'Deg08'
        spec.mode = 2; spec.p1 = 0.8; spec.lambda = 0.8;
    otherwise
        error('set_cltm_threshold_spec:UnknownMode', 'Unknown threshold mode: %s', modeName);
end

if spec.mode == 1
    a = spec.p1; b = spec.p2;
    spec.mean = a / (a + b);
    spec.variance = (a * b) / (((a + b) ^ 2) * (a + b + 1.0));
end

if spec.mode == 2
    if nargin < 2 || isempty(net)
        error('set_cltm_threshold_spec:NeedNet', 'Degree-correlated mode requires the network struct.');
    end
    indeg = full(sum(spones(net.A_eff), 1))';
    dmin = min(indeg);
    dmax = max(indeg);
    if dmax > dmin
        dhat = (indeg - dmin) / (dmax - dmin);
    else
        dhat = 0.5 * ones(net.N, 1);
    end
    spec.dhat = dhat;
    spec.degree_kind = 'unweighted_indegree_on_A_eff';
    spec.indegree = indeg;
    % Mixture mean and variance under independent U(0,1) and fixed dhat.
    lam = spec.lambda;
    spec.mean = (1.0 - lam) * 0.5 + lam * mean(dhat);
    spec.variance = ((1.0 - lam) ^ 2) / 12.0 + (lam ^ 2) * var(dhat, 1);
end

if spec.mode == 0
    if isappdata(0, 'CLTM_THR_SPEC')
        rmappdata(0, 'CLTM_THR_SPEC');
    end
else
    setappdata(0, 'CLTM_THR_SPEC', spec);
end
end
