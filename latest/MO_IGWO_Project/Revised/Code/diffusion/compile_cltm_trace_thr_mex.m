function ok = compile_cltm_trace_thr_mex()
%COMPILE_CLTM_TRACE_THR_MEX  Build the Stage 9 threshold-aware CLTM kernel.
thisDir = fileparts(mfilename('fullpath'));
src = fullfile(thisDir, 'cltm_mc_trace_thr_mex.cpp');
mexOut = fullfile(thisDir, ['cltm_mc_trace_thr_mex.' mexext]);
if ~isfile(src)
    error('compile_cltm_trace_thr_mex:MissingSource', 'Missing %s', src);
end
try
    mex('-R2018a', '-O', src, '-outdir', thisDir);
catch ME
    fprintf('mex failed (%s); trying MinGW g++.\n', ME.message);
    compile_with_mingw(src, mexOut);
end
ok = isfile(mexOut);
if ~ok
    error('compile_cltm_trace_thr_mex:Failed', 'Could not build cltm_mc_trace_thr_mex.');
end
fprintf('OK: %s\n', mexOut);
end

function compile_with_mingw(src, mexOut)
ml = matlabroot;
gpp = 'D:\MinGW64\mingw64\bin\g++.exe';
if ~isfile(gpp)
    error('compile_cltm_trace_thr_mex:NoCompiler', 'Neither mex nor MinGW g++ is available.');
end
cmd = sprintf(['"%s" -shared -O2 -DMATLAB_MEX_FILE -I"%s" -I"%s" "%s" ' ...
    '-L"%s" -llibmx -llibmex -llibmat -o "%s"'], ...
    gpp, fullfile(ml, 'extern', 'include'), fullfile(ml, 'simulink', 'include'), ...
    src, fullfile(ml, 'extern', 'lib', 'win64', 'mingw64'), mexOut);
[status, out] = system(cmd);
if status ~= 0
    error('compile_cltm_trace_thr_mex:GppFailed', '%s', out);
end
end
