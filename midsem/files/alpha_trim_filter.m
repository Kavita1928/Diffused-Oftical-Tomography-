%% alpha_trim_filter.m
% Applies alpha-trimmed mean filtering to the reconstructed absorption map.
%
% Paper Section 2.2.2:
%   "alpha-trimmed mean filtering is used for smoothing the image.
%    Based on order statistics, the filter varies between mean and median.
%    Mask size (5x5), alpha = 20."
%
% Since the FEM solution is on an unstructured mesh (not a regular grid),
% we first rasterise the absorption map onto a regular grid, apply the
% filter, then read back values to the FEM elements.
%
% INPUTS
%   mesh    – mesh struct
%   mu_a    – [nElem x 1]  absorption values (at element centroids)
%   cfg     – config struct (cfg.filter.maskSize, cfg.filter.alpha)
% OUTPUT
%   mu_a_f  – [nElem x 1]  filtered absorption values

function mu_a_f = alpha_trim_filter(mesh, mu_a, cfg)

    maskSz = cfg.filter.maskSize;   % 5
    alpha  = cfg.filter.alpha;      % 20 → trim alpha/2 = 10 from each end
    R      = mesh.R;

    % ── 1. Rasterise element centroids onto regular grid ─────────────────
    nGrid  = 64;   % 64×64 pixel grid
    xvec   = linspace(-R, R, nGrid);
    yvec   = linspace(-R, R, nGrid);
    [Xg, Yg] = meshgrid(xvec, yvec);   % [nGrid x nGrid]

    % Element centroids
    cx_e = mean(mesh.nodes(mesh.tri,1), 2);
    cy_e = mean(mesh.nodes(mesh.tri,2), 2);

    % Interpolate from centroids to grid using scattered interpolant
    F    = scatteredInterpolant(cx_e, cy_e, mu_a, 'natural','nearest');
    grid = F(Xg, Yg);   % [nGrid x nGrid]

    % Mask points outside domain circle
    outside = (Xg.^2 + Yg.^2) > R^2;
    grid(outside) = 0;

    % ── 2. Apply alpha-trimmed mean filter ───────────────────────────────
    nTrim  = floor(alpha / 2);   % number to trim from each tail
    half   = floor(maskSz / 2);
    grid_f = grid;

    for row = 1:nGrid
        for col = 1:nGrid
            if outside(row,col), continue; end
            r1 = max(1,row-half); r2 = min(nGrid,row+half);
            c1 = max(1,col-half); c2 = min(nGrid,col+half);
            patch = grid(r1:r2, c1:c2);
            vals  = sort(patch(:));
            nv    = numel(vals);
            trim  = min(nTrim, floor(nv/2)-1);
            if trim < 0, trim=0; end
            vals_trim = vals(trim+1 : nv-trim);
            grid_f(row,col) = mean(vals_trim);
        end
    end

    % ── 3. Read back to FEM element centroids ────────────────────────────
    F2 = scatteredInterpolant( ...
            Xg(~outside), Yg(~outside), grid_f(~outside), ...
            'natural','nearest');
    mu_a_f = F2(cx_e, cy_e);
    mu_a_f = max(cfg.bg_mu_a*0.1, mu_a_f);
end
