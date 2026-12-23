function smoke_stage6()
%SMOKE_STAGE6  One-run CKM-Peoria B=500 check before the full Stage 6 suite.
run_stage6_anytime_budget({'CKM_Peoria'}, 500, 1);
end
