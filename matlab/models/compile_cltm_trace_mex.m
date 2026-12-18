function ok = compile_cltm_trace_mex()
%COMPILE_CLTM_TRACE_MEX  Build the traced CLTM kernel used by MO_IGWO_set.
thisDir = fileparts(mfilename('fullpath'));
src = fullfile(thisDir, 'cltm_mc_trace_mex.cpp');
mexOut = fullfile(thisDir, ['cltm_mc_trace_mex.' mexext]);
if isfile(mexOut)
    fprintf('CLTM trace MEX already present: %s\n', mexOut);
    ok = true;
    return;
end
if ~isfile(src)
    error('compile_cltm_trace_mex:MissingSource', 'Missing %s', src);
end
mex('-R2018a', '-O', src, '-outdir', thisDir);
ok = isfile(mexOut);
if ~ok
    error('compile_cltm_trace_mex:Failed', 'Could not build cltm_mc_trace_mex.');
end
fprintf('OK: %s\n', mexOut);
end
