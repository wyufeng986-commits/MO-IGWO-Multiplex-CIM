function profile = build_network_profile(N, L, out_degrees, dataset_key)
%BUILD_NETWORK_PROFILE  Classify multiplex benchmark for adaptive MO-IGWO.
%
% Profiles (four paper benchmarks):
%   tiny_sparse_genetic  — Oryctolagus-like (N~1e2, mean deg <~2, many isolates)
%   tiny_dense_social    — CS-Aarhus-like (N~60, dense social, no isolates)
%   medium_sparse_genetic — Plasmodium-like (N~1e3, sparse genetic)
%   dense_neuronal        — C. elegans-like (small/medium, high mean deg, no isolates)
%   large_sparse_genetic  — legacy Drosophila-like (N~1e4; optional / not in B1–B4)

if nargin < 4
    dataset_key = '';
end
out_degrees = out_degrees(:);
if numel(out_degrees) ~= N
    error('build_network_profile:SizeMismatch', 'out_degrees length must equal N');
end

mean_deg = mean(out_degrees);
med_deg = median(out_degrees);
max_deg = max(out_degrees);
min_deg = min(out_degrees);
frac_iso = mean(out_degrees <= 0);
n_edges_proxy = sum(out_degrees);

key = lower(char(string(dataset_key)));
if contains(key, 'oryctolagus')
    net_type = 'tiny_sparse_genetic';
elseif contains(key, 'csaarhus') || contains(key, 'aarhus')
    net_type = 'tiny_dense_social';
elseif contains(key, 'drosophila')
    net_type = 'large_sparse_genetic';
elseif contains(key, 'celegans') || contains(key, 'neuronal')
    net_type = 'dense_neuronal';
elseif contains(key, 'plasmodium')
    net_type = 'medium_sparse_genetic';
else
    if N <= 100 && mean_deg >= 5 && frac_iso < 0.02
        net_type = 'tiny_dense_social';
    elseif N <= 250 && mean_deg < 2.5
        net_type = 'tiny_sparse_genetic';
    elseif N >= 4000
        net_type = 'large_sparse_genetic';
    elseif mean_deg >= 8 && frac_iso < 0.02
        net_type = 'dense_neuronal';
    else
        net_type = 'medium_sparse_genetic';
    end
end

profile = struct();
profile.net_type = net_type;
profile.dataset_key = char(string(dataset_key));
profile.N = N;
profile.L = L;
profile.mean_deg = mean_deg;
profile.med_deg = med_deg;
profile.min_deg = min_deg;
profile.max_deg = max_deg;
profile.frac_isolates = frac_iso;
profile.n_edges_proxy = n_edges_proxy;
profile.description = describe_type(net_type);
end

function s = describe_type(net_type)
switch net_type
    case 'tiny_sparse_genetic'
        s = 'Tiny sparse genetic multiplex: low degree, many isolates; avoid zero-cost collapse.';
    case 'tiny_dense_social'
        s = 'Tiny dense social multiplex (CS-Aarhus): no isolates; g2 starts above 0.';
    case 'medium_sparse_genetic'
        s = 'Medium sparse genetic multiplex: low-cost band 40–120 plus high-cost tail to 450.';
    case 'large_sparse_genetic'
        s = 'Large sparse genetic multiplex: expensive MC; lighter operators, scaled caps.';
    case 'dense_neuronal'
        s = 'Dense neuronal multiplex: few/no isolates; costs start higher.';
    otherwise
        s = 'Unknown';
end
end
