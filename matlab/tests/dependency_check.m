%DEPENDENCY_CHECK Static dependency and toolbox report for the tree.
%
%   dependency_check
%
% Runs matlab.codetools.requiredFilesAndProducts on every workflow script and
% test and prints the resolved files, flagging any path outside matlab/, and
% the required products (toolboxes). Known gaps (files not shipped) are listed
% separately and do not stop the check.
%
% Copyright (c) 2026 Olugboji Lab, University of Rochester
% SPDX-License-Identifier: GPL-3.0-or-later

clear; clc;
maxNumCompThreads(4);

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(root, 'functions'));
addpath(fullfile(root, 'third_party', 'jlab'));
addpath(fullfile(root, 'third_party', 'sacchi'));
addpath(fullfile(root, 'third_party', 'other'));

targets = [dir(fullfile(root, 'workflow', '*.m')); dir(fullfile(here, 'run_tests.m'))];
rootCanon = char(java.io.File(root).getCanonicalPath());

allProducts = {};
for i = 1:numel(targets)
    f = fullfile(targets(i).folder, targets(i).name);
    [files, products] = matlab.codetools.requiredFilesAndProducts(f);
    fprintf('\n## %s\n', targets(i).name);
    outside = 0;
    for j = 1:numel(files)
        fc = char(java.io.File(files{j}).getCanonicalPath());
        if ~strncmp(fc, rootCanon, numel(rootCanon))
            fprintf('  OUTSIDE %s\n', fc);
            outside = outside + 1;
        end
    end
    fprintf('  resolved files: %d, outside matlab/: %d\n', numel(files), outside);
    for j = 1:numel(products)
        fprintf('  product: %s\n', products(j).Name);
        allProducts{end+1} = products(j).Name;
    end
end

fprintf('\n## products (unique)\n');
u = unique(allProducts);
for j = 1:numel(u), fprintf('  %s\n', u{j}); end
