function features = extract_bkf_y_shearlab_features(image_path, varargin)
%EXTRACT_BKF_Y_SHEARLAB_FEATURES Extract 8 BKF features from Y-channel shearlet subbands.
%
% Usage from MATLAB:
%   features = extract_bkf_y_shearlab_features('img.png');
%   features = extract_bkf_y_shearlab_features('img.png', 'ManualIndices', '6,8,13,15');
%   features = extract_bkf_y_shearlab_features('img.png', 'ClearCache', true);
%
% Usage from Python MATLAB Engine:
%   feats = eng.extract_bkf_y_shearlab_features(path, nargout=1)
%
% Output order is fixed:
%   [p_dir1 p_dir2 p_dir3 p_dir4 c_dir1 c_dir2 c_dir3 c_dir4]
%
% Main backend:
%   ShearLab3D functions SLgetShearletSystem2D + SLsheardec2D.
%
% Notes:
%   1) This file extracts Y from RGB manually, so Image Processing Toolbox is
%      not required for RGB->YCbCr conversion.
%   2) If ManualIndices is empty, four shearlet coefficient maps are selected
%      automatically from TargetScale. For reproducible article-style runs,
%      it is better to set ManualIndices after checking the coefficient layout
%      in your local ShearLab version.
%   3) The BKF parameters are estimated by the moment formula used in [11].
%   4) ShearLab system creation is cached by image size and transform
%      parameters. This avoids rebuilding the same shearlet system for every
%      attacked image in Python -> MATLAB batch calls.

    opts = parseOptions(varargin{:});

    if ~(ischar(image_path) || isstring(image_path))
        error('image_path must be char/string path.');
    end
    image_path = char(image_path);
    if exist(image_path, 'file') ~= 2
        error('Image not found: %s', image_path);
    end

    I = imread(image_path);
    Y = localToY(I);

    if opts.ResizeToSquare > 0
        Y = resizeToSquare(Y, opts.ResizeToSquare);
    end

    subbands = getFourShearletSubbands(Y, opts);

    p = nan(1, 4);
    c = nan(1, 4);
    for k = 1:4
        [p(k), c(k)] = bkfParamsMoment(subbands{k}, opts.TrimQuantile, opts.EpsValue);
    end

    features = double([p, c]);
end

% -------------------------------------------------------------------------
% Options
% -------------------------------------------------------------------------
function opts = parseOptions(varargin)
    opts = struct();
    opts.NumScales = 2;
    opts.ShearLevels = [1 2];
    opts.TargetScale = 2;
    opts.Full = 0;
    opts.UseGPU = 0;
    opts.TrimQuantile = NaN;
    opts.EpsValue = 1e-12;
    opts.ManualIndices = [];
    opts.Selection = 'even'; % even | first | energy
    opts.ResizeToSquare = 0; % 0 = no resize
    opts.Verbose = false;
    opts.ClearCache = false;

    if mod(numel(varargin), 2) ~= 0
        error('Name-value arguments expected.');
    end

    for i = 1:2:numel(varargin)
        name = lower(char(varargin{i}));
        value = varargin{i + 1};
        switch name
            case lower('NumScales')
                opts.NumScales = double(value);
            case lower('ShearLevels')
                opts.ShearLevels = parseNumericList(value);
            case lower('TargetScale')
                opts.TargetScale = double(value);
            case lower('Full')
                opts.Full = double(value);
            case lower('UseGPU')
                opts.UseGPU = double(value);
            case lower('TrimQuantile')
                opts.TrimQuantile = double(value);
            case lower('EpsValue')
                opts.EpsValue = double(value);
            case lower('ManualIndices')
                opts.ManualIndices = parseNumericList(value);
            case lower('Selection')
                opts.Selection = lower(char(value));
            case lower('ResizeToSquare')
                opts.ResizeToSquare = double(value);
            case lower('Verbose')
                opts.Verbose = logical(value);
            case lower('ClearCache')
                opts.ClearCache = logical(value);
            otherwise
                error('Unknown option: %s', name);
        end
    end

    opts.NumScales = max(1, round(opts.NumScales));
    opts.TargetScale = max(1, round(opts.TargetScale));
    opts.Full = round(opts.Full);
    opts.UseGPU = round(opts.UseGPU);

    if isempty(opts.ShearLevels)
        opts.ShearLevels = ones(1, opts.NumScales);
    end
    if numel(opts.ShearLevels) < opts.NumScales
        opts.ShearLevels(end+1:opts.NumScales) = opts.ShearLevels(end);
    end
    opts.ShearLevels = round(opts.ShearLevels(:).');
end

function arr = parseNumericList(value)
    if isempty(value)
        arr = [];
        return;
    end
    if isnumeric(value)
        arr = double(value(:).');
        return;
    end
    txt = strtrim(char(value));
    if isempty(txt)
        arr = [];
        return;
    end
    txt = strrep(txt, ';', ',');
    parts = regexp(txt, ',', 'split');
    arr = [];
    for i = 1:numel(parts)
        s = strtrim(parts{i});
        if ~isempty(s)
            arr(end+1) = str2double(s); %#ok<AGROW>
        end
    end
    arr = arr(~isnan(arr));
end

% -------------------------------------------------------------------------
% Image helpers
% -------------------------------------------------------------------------
function Y = localToY(I)
    I = double(I);
    if ndims(I) == 2
        Y = I;
        return;
    end
    if size(I, 3) < 3
        Y = I(:, :, 1);
        return;
    end
    R = I(:, :, 1);
    G = I(:, :, 2);
    B = I(:, :, 3);
    Y = 0.299 .* R + 0.587 .* G + 0.114 .* B;
end

function Y2 = resizeToSquare(Y, sizeOut)
    sizeOut = round(sizeOut);
    if sizeOut <= 0
        Y2 = Y;
        return;
    end
    if exist('imresize', 'file') == 2
        Y2 = imresize(Y, [sizeOut, sizeOut], 'bicubic');
    else
        % Minimal fallback without Image Processing Toolbox.
        [h, w] = size(Y);
        [xq, yq] = meshgrid(linspace(1, w, sizeOut), linspace(1, h, sizeOut));
        Y2 = interp2(double(Y), xq, yq, 'cubic');
        Y2(isnan(Y2)) = 0;
    end
end

% -------------------------------------------------------------------------
% Shearlet extraction
% -------------------------------------------------------------------------
function subbands = getFourShearletSubbands(Y, opts)
    if exist('SLgetShearletSystem2D', 'file') == 2 && exist('SLsheardec2D', 'file') == 2
        subbands = getFourSubbandsShearLab3D(Y, opts);
        return;
    end

    % Optional fallback for MATLAB Wavelet Toolbox shearletSystem.
    if exist('shearletSystem', 'file') == 2 && exist('sheart2', 'file') == 2
        subbands = getFourSubbandsWaveletToolbox(Y, opts);
        return;
    end

    error(['Neither ShearLab3D functions nor MATLAB shearletSystem were found. ', ...
           'Add ShearLab3D to MATLAB path, for example: addpath(genpath(''D:\path\ShearLab3D''))']);
end

function subbands = getFourSubbandsShearLab3D(Y, opts)
    Y = double(Y);
    rows = size(Y, 1);
    cols = size(Y, 2);

    % Cache ShearLab system construction. SLgetShearletSystem2D is relatively
    % expensive and does not need to be rebuilt for every attacked image when
    % image size and transform parameters are unchanged.
    persistent cachedSystem cachedKey cachedBuildCount

    if isempty(cachedBuildCount)
        cachedBuildCount = 0;
    end

    if opts.ClearCache
        cachedSystem = [];
        cachedKey = '';
        cachedBuildCount = 0;
        if opts.Verbose
            fprintf('ShearLab system cache cleared.\n');
        end
    end

    systemKey = makeShearletSystemCacheKey(rows, cols, opts);
    cacheHit = ~isempty(cachedSystem) && ~isempty(cachedKey) && strcmp(cachedKey, systemKey);

    if cacheHit
        shearletSystem = cachedSystem;
    else
        % Common ShearLab3D call signature.
        shearletSystem = SLgetShearletSystem2D(...
            opts.UseGPU, rows, cols, opts.NumScales, opts.ShearLevels, opts.Full);
        cachedSystem = shearletSystem;
        cachedKey = systemKey;
        cachedBuildCount = cachedBuildCount + 1;
    end

    coeffs = SLsheardec2D(Y, shearletSystem);
    coeffs = double(gatherIfNeeded(coeffs));

    nCoeff = size(coeffs, 3);
    idx = chooseSubbandIndicesShearLab3D(shearletSystem, coeffs, opts);

    subbands = cell(1, 4);
    for k = 1:4
        subbands{k} = coeffs(:, :, idx(k));
    end

    if opts.Verbose
        if cacheHit
            fprintf('ShearLab system cache: HIT | key=%s | builds=%d\n', systemKey, cachedBuildCount);
        else
            fprintf('ShearLab system cache: MISS | key=%s | builds=%d\n', systemKey, cachedBuildCount);
        end
        fprintf('Selected ShearLab coefficient indices: %s\n', mat2str(idx));
        if isfield(shearletSystem, 'shearletIdxs')
            disp('Selected shearletIdxs rows:');
            tmp = shearletSystem.shearletIdxs;
            if size(tmp, 1) ~= nCoeff && size(tmp, 2) == nCoeff
                tmp = tmp.';
            end
            disp(tmp(idx, :));
        end
    end
end

function key = makeShearletSystemCacheKey(rows, cols, opts)
    shearLevelsText = sprintf('%d,', round(opts.ShearLevels(:).'));
    key = sprintf('rows=%d|cols=%d|numScales=%d|shearLevels=%s|full=%d|useGPU=%d', ...
        rows, cols, round(opts.NumScales), shearLevelsText, round(opts.Full), round(opts.UseGPU));
end

function x = gatherIfNeeded(x)
    if isa(x, 'gpuArray')
        x = gather(x);
    end
end

function idx = chooseSubbandIndicesShearLab3D(shearletSystem, coeffs, opts)
    nCoeff = size(coeffs, 3);
    if ~isempty(opts.ManualIndices)
        idx = round(opts.ManualIndices(:).');
        if numel(idx) ~= 4
            error('ManualIndices must contain exactly 4 coefficient indices.');
        end
        if any(idx < 1) || any(idx > nCoeff)
            error('ManualIndices out of range. Valid range: 1..%d', nCoeff);
        end
        return;
    end

    if isfield(shearletSystem, 'shearletIdxs')
        sidx = shearletSystem.shearletIdxs;
        if size(sidx, 1) ~= nCoeff && size(sidx, 2) == nCoeff
            sidx = sidx.';
        end
        if size(sidx, 1) == nCoeff && size(sidx, 2) >= 2
            % In ShearLab3D, rows are commonly [cone, scale, shear].
            cone = sidx(:, 1);
            scale = sidx(:, 2);
            cand = find(cone ~= 0 & scale == opts.TargetScale);
            if isempty(cand)
                cand = find(cone ~= 0);
            end
            if isempty(cand)
                cand = 1:nCoeff;
            end
            [~, order] = sortrows(sidx(cand, :));
            cand = cand(order);
            idx = reduceCandidatesToFour(cand, coeffs, opts.Selection);
            return;
        end
    end

    % Fallback: skip the first coefficient if it is low-pass-like.
    cand = 2:nCoeff;
    if numel(cand) < 4
        cand = 1:nCoeff;
    end
    idx = reduceCandidatesToFour(cand, coeffs, opts.Selection);
end

function idx = reduceCandidatesToFour(cand, coeffs, selection)
    cand = cand(:).';
    if numel(cand) < 4
        error('Could not select four directional subbands; only %d candidates found.', numel(cand));
    end

    switch lower(selection)
        case 'first'
            pos = 1:4;
            idx = cand(pos);
        case 'energy'
            % If real coeffs are not available here, this degenerates safely.
            e = zeros(size(cand));
            for i = 1:numel(cand)
                band = coeffs(:, :, min(cand(i), size(coeffs, 3)));
                e(i) = sum(abs(band(:)).^2);
            end
            [~, ord] = sort(e, 'descend');
            idx = sort(cand(ord(1:4)));
        otherwise % 'even'
            pos = unique(round(linspace(1, numel(cand), 4)), 'stable');
            while numel(pos) < 4
                missing = setdiff(1:numel(cand), pos, 'stable');
                pos(end+1) = missing(1); %#ok<AGROW>
            end
            idx = cand(pos(1:4));
    end
    idx = round(idx(:).');
end

function subbands = getFourSubbandsWaveletToolbox(Y, opts)
    % This is a fallback, not the primary route. Prefer ShearLab3D.
    Y = double(Y);
    sls = shearletSystem('ImageSize', size(Y), 'NumScales', opts.NumScales);
    coeffs = sheart2(sls, Y);
    coeffs = double(coeffs);
    nCoeff = size(coeffs, 3);

    if ~isempty(opts.ManualIndices)
        idx = round(opts.ManualIndices(:).');
    else
        cand = 2:nCoeff;
        if numel(cand) < 4
            cand = 1:nCoeff;
        end
        idx = reduceCandidatesToFour(cand, coeffs, opts.Selection);
    end
    if numel(idx) ~= 4 || any(idx < 1) || any(idx > nCoeff)
        error('Invalid selected coefficient indices for shearletSystem fallback.');
    end

    subbands = cell(1, 4);
    for k = 1:4
        subbands{k} = coeffs(:, :, idx(k));
    end
end

% -------------------------------------------------------------------------
% BKF moment estimator
% -------------------------------------------------------------------------
function [pHat, cHat] = bkfParamsMoment(band, trimQuantile, epsValue)
    x = double(band(:));
    x = x(isfinite(x));

    if isempty(x) || numel(x) < 4
        pHat = NaN;
        cHat = NaN;
        return;
    end

    if ~isnan(trimQuantile) && trimQuantile > 0 && trimQuantile < 100
        ax = abs(x);
        thr = localPercentile(ax, trimQuantile);
        x = x(ax <= thr);
        if numel(x) < 4
            pHat = NaN;
            cHat = NaN;
            return;
        end
    end

    x = x - mean(x);
    n = numel(x);
    m2 = mean(x.^2);
    m4 = mean(x.^4);

    if ~isfinite(m2) || ~isfinite(m4) || m2 <= epsValue || m4 <= epsValue
        pHat = NaN;
        cHat = NaN;
        return;
    end

    numerator = 3 * (n - 2) * (n - 3) * (m2^2);
    denominator = (n - 1) * ((n + 1) * m4 - 3 * (n - 1) * (m2^2));

    if ~isfinite(denominator) || abs(denominator) <= epsValue
        pHat = NaN;
        cHat = NaN;
        return;
    end

    pHat = numerator / denominator;
    if ~isfinite(pHat) || pHat <= epsValue
        pHat = NaN;
        cHat = NaN;
        return;
    end

    cHat = (n * m2) / ((n - 1) * pHat);
    if ~isfinite(cHat) || cHat <= epsValue
        cHat = NaN;
    end
end

function q = localPercentile(x, pct)
    x = sort(double(x(:)));
    n = numel(x);
    if n == 0
        q = NaN;
        return;
    end
    pct = min(max(double(pct), 0), 100);
    pos = 1 + (n - 1) * pct / 100;
    lo = floor(pos);
    hi = ceil(pos);
    if lo == hi
        q = x(lo);
    else
        q = x(lo) + (pos - lo) * (x(hi) - x(lo));
    end
end
