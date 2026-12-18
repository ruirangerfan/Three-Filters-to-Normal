% Headless Octave runner for matlab_code/demo.m (3F2N reference implementation).
%
% demo.m defines its helper functions at the end of the script, which Octave
% does not accept, and ends with figure windows. This runner reads demo.m,
% places the helper functions first, drops "clear all" and the Visualization
% section, substitutes the dataset name and third filter, runs it and prints
% e_A / e_P. Nothing in the upstream file is modified.
%
% Usage: octave-cli run_demo_octave.m <demo.m> <data_root> [dataset ...]
%   environment: TFTN_OUTPUT_DIR (optional) receives <dataset>_<filter>.png
%                (estimated normal map, (1-n)/2 colouring as in demo.m).

args = argv();
demo_file = args{1};
data_root = args{2};
datasets = args(3:end);
if isempty(datasets)
  datasets = {'torusknot'};
end
if !exist('nanmedian')
  addpath(fileparts(mfilename('fullpath')));
end
out_dir = getenv('TFTN_OUTPUT_DIR');

src = fileread(demo_file);
k_fun = strfind(src, '%% additional functions');
k_vis = strfind(src, '%% Visualization');
if isempty(k_fun) || isempty(k_vis)
  error('unexpected demo.m layout');
end
main_part = strrep(src(1:k_vis(1) - 1), 'clear all;', '');
main_part = strrep(main_part, 'clc;', '');
fun_part = src(k_fun(1):end);

work = tempname();
mkdir(work);
n_fail = 0;
for d = 1:numel(datasets)
  for filt = {'median', 'mean'}
    body = strrep(main_part, 'third_filter = ''median'';', ...
                  sprintf('third_filter = ''%s'';', filt{1}));
    body = strrep(body, 'dataset_name = ''torusknot'';', ...
                  sprintf('dataset_name = ''%s'';', datasets{d}));
    script = fullfile(work, sprintf('tftn_demo_%d_%s.m', d, filt{1}));
    fid = fopen(script, 'w');
    fprintf(fid, '1;\n%s\n%s\n', fun_part, body);
    fclose(fid);
    old = cd(data_root);
    t0 = tic();
    source(script);
    t = toc(t0);
    cd(old);
    printf('[octave] %-10s FD-%-6s eA = %.3f deg  eP(30,25,20,15,10,5) = %s  (%.2f s incl. loading)\n', ...
           datasets{d}, filt{1}, ea, mat2str(ep', 4), t);
    if !isfinite(ea)
      n_fail++;
    end
    if !isempty(out_dir)
      imwrite(min(max(nt_vis, 0), 1), fullfile(out_dir, sprintf('%s_%s_octave.png', datasets{d}, filt{1})));
      imwrite(uint8(255 * min(error_map / 90, 1)), fullfile(out_dir, sprintf('%s_%s_error.png', datasets{d}, filt{1})));
    end
  end
end
confirm_recursive_rmdir(false);
rmdir(work, 's');
if n_fail > 0
  exit(1);
end
