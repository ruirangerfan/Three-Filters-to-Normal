function m = nanmedian(x, dim)
  % Minimal replacement for statistics-package nanmedian (median ignoring NaN).
  if nargin < 2
    dim = find(size(x) != 1, 1);
    if isempty(dim), dim = 1; end
  end
  perm = [dim, setdiff(1:max(ndims(x), dim), dim)];
  xp = permute(x, perm);
  sz = size(xp);
  xp = reshape(xp, sz(1), []);
  xs = sort(xp, 1);            % NaN values sort last
  n = sum(!isnan(xs), 1);
  m = NaN(1, columns(xs));
  for k = find(n > 0)
    h = n(k) / 2;
    if mod(n(k), 2)
      m(k) = xs(ceil(h), k);
    else
      m(k) = (xs(h, k) + xs(h + 1, k)) / 2;
    end
  end
  sz(1) = 1;
  m = ipermute(reshape(m, sz), perm);
end
