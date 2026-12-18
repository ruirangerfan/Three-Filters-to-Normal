function m = nanmean(x, dim)
  % Minimal replacement for statistics-package nanmean (mean ignoring NaN).
  if nargin < 2
    dim = find(size(x) != 1, 1);
    if isempty(dim), dim = 1; end
  end
  valid = !isnan(x);
  x(!valid) = 0;
  m = sum(x, dim) ./ sum(valid, dim);
end
