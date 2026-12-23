function ks = fair_kshell(A)
%FAIR_KSHELL  Shell index on a symmetric zero-diagonal adjacency matrix.
n = size(A, 1);
deg = full(sum(A, 2));
alive = true(n, 1);
ks = zeros(n, 1);
k = 0;
while any(alive)
    k = k + 1;
    changed = true;
    while changed
        changed = false;
        victims = find(alive & deg < k);
        if isempty(victims)
            break;
        end
        for t = 1:numel(victims)
            i = victims(t);
            if ~alive(i)
                continue;
            end
            alive(i) = false;
            ks(i) = k - 1;
            nbrs = find(A(i, :));
            for nb = nbrs
                if alive(nb)
                    deg(nb) = deg(nb) - 1;
                end
            end
            changed = true;
        end
    end
end
end
