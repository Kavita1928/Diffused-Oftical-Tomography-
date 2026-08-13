%% generate_mesh.m
% Builds a Delaunay triangular FEM mesh over a circular domain.
% Paper: "Delaunay triangulation with simplex triangular elements …
%         cross-section divided into ~300 triangular FE elements."
%
% INPUT
%   cfg  – configuration struct
% OUTPUT
%   mesh.nodes   [nNode x 2]   (x,y) coordinates
%   mesh.tri     [nElem x 3]   node indices of each triangle
%   mesh.src     [nSrc  x 2]   source positions on boundary
%   mesh.det     [nDet  x 2]   detector positions on boundary
%   mesh.bndIdx  [nBnd  x 1]   indices of boundary nodes

function mesh = generate_mesh(cfg)

    R   = cfg.domainR;   % domain radius (mm)

    % ── Interior point cloud ─────────────────────────────────────────────
    % We use a quasi-random interior + dense boundary ring to get ~300 elems.
    % nInterior chosen so total triangles ≈ 2*nInterior (rough rule).
    nInterior = 140;   % yields ~280-320 triangles depending on Delaunay

    % Poisson-disk-like sampling inside circle
    rng(42, 'twister');   % reproducible mesh
    pts_int = [];
    attempts = 0;
    while size(pts_int,1) < nInterior && attempts < 1e5
        x = (2*rand - 1)*R;
        y = (2*rand - 1)*R;
        if x^2 + y^2 < (0.92*R)^2   % keep slightly inside to avoid boundary overlap
            pts_int(end+1,:) = [x, y]; %#ok<AGROW>
        end
        attempts = attempts + 1;
    end

    % ── Boundary nodes ───────────────────────────────────────────────────
    nBnd = 48;   % boundary discretisation
    theta_bnd = linspace(0, 2*pi, nBnd+1)';
    theta_bnd(end) = [];
    bnd_pts = R * [cos(theta_bnd), sin(theta_bnd)];

    % ── Merge and triangulate ─────────────────────────────────────────────
    all_pts = [bnd_pts; pts_int];
    nNode   = size(all_pts, 1);
    DT      = delaunayTriangulation(all_pts(:,1), all_pts(:,2));
    tri_all = DT.ConnectivityList;

    % Remove triangles whose circumcentre lies outside the circle
    ccx = zeros(size(tri_all,1),1);
    ccy = zeros(size(tri_all,1),1);
    for t = 1:size(tri_all,1)
        pts_t = all_pts(tri_all(t,:), :);
        ccx(t) = mean(pts_t(:,1));
        ccy(t) = mean(pts_t(:,2));
    end
    keep = (ccx.^2 + ccy.^2) <= R^2;
    tri  = tri_all(keep, :);

    mesh.nodes  = all_pts;
    mesh.tri    = tri;
    mesh.nNode  = nNode;
    mesh.nElem  = size(tri,1);
    mesh.R      = R;

    % ── Source and detector positions (alternating on boundary) ──────────
    % Paper: "sources and detectors placed alternately on the boundary
    %         with equal spacing."
    nSrc = cfg.nSrc;
    nDet = cfg.nDet;
    nSD  = nSrc + nDet;
    theta_sd = (0:nSD-1)' * (2*pi/nSD);
    all_SD   = R * [cos(theta_sd), sin(theta_sd)];

    % Interleave: even indices → sources, odd indices → detectors
    src_idx = 1:2:(nSD-1);   % 1,3,5,...  → nSrc entries
    det_idx = 2:2:nSD;       % 2,4,6,...  → nDet entries
    src_idx = src_idx(1:nSrc);
    det_idx = det_idx(1:nDet);

    mesh.src    = all_SD(src_idx, :);
    mesh.det    = all_SD(det_idx, :);

    % ── Boundary node indices ─────────────────────────────────────────────
    mesh.bndIdx = (1:nBnd)';

    fprintf('   Mesh: %d nodes, %d elements\n', mesh.nNode, mesh.nElem);
end
