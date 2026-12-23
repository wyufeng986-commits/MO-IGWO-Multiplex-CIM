function varargout = cltm_mc_eval(rp, ci, av, seed_state, useAsync, mcSeeds)
%CLTM_MC_EVAL  Dispatch CLTM evaluation to the uniform or Stage 9 threshold kernel.
%   Default path calls the original uniform-threshold MEX. Stage 9 sets
%   application data CLTM_THR_SPEC before search and final re-evaluation.

spec = [];
if isappdata(0, 'CLTM_THR_SPEC')
    spec = getappdata(0, 'CLTM_THR_SPEC');
end

if isempty(spec) || ~isstruct(spec) || ~isfield(spec, 'mode') || spec.mode == 0
    [pos, neg, credit, frontier] = cltm_mc_trace_mex(rp, ci, av, seed_state, useAsync, mcSeeds);
else
    dhat = zeros(numel(seed_state), 1);
    if isfield(spec, 'dhat') && ~isempty(spec.dhat)
        dhat = spec.dhat(:);
    end
    [pos, neg, credit, frontier] = cltm_mc_trace_thr_mex( ...
        rp, ci, av, seed_state, useAsync, mcSeeds, ...
        spec.mode, spec.p1, spec.p2, dhat);
end

if nargout <= 1
    varargout = {pos};
elseif nargout == 2
    varargout = {pos, neg};
else
    varargout = {pos, neg, credit, frontier};
end
end
