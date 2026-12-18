function i=RouletteWheelSelection(p)
    p = p(:)' / sum(p);
    r = rand;
    c = cumsum(p);
    i = find(r <= c, 1, 'first');
    if isempty(i)
        i = numel(p);
    end
end
