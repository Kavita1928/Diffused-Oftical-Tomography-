%% DOT_hybrid_recon_single.m
% =========================================================================
%
% "Contrast improvement of continuous wave diffuse optical tomography
%  reconstruction by hybrid approach using least square and genetic algorithm"
%
% USAGE:
%   DOT_hybrid_recon_single          % default: Phantom P2
%   DOT_hybrid_recon_single('P2')    % single inclusion, 16 src/det
%   DOT_hybrid_recon_single('P3')    % circle + ellipse, 16 src/det
%   DOT_hybrid_recon_single('P4')    % two inclusions diff mu_a, 16 src/det
%   DOT_hybrid_recon_single('EXP')   % experimental analogue, 7 src/det
%
% REQUIREMENTS: MATLAB R2016b+, no toolboxes required.
% =========================================================================

function DOT_hybrid_recon_single(phantomID)

    if nargin < 1, phantomID = 'P2'; end
    clc;

    fprintf('\n========================================\n');
    fprintf(' CW-DOT Hybrid Reconstruction\n');
    fprintf(' Patra & Dutta, JBO 20(7) 075009, 2015\n');
    fprintf(' Phantom: %s\n', phantomID);
    fprintf('========================================\n\n');

    % ── Step 1: Configuration ────────────────────────────────────────────
    cfg = get_config(phantomID);

    % ── Step 2: FEM Mesh ─────────────────────────────────────────────────
    fprintf('[1/6] Building FEM mesh...\n');
    mesh = generate_mesh(cfg);

    % ── Step 3: Ground-truth phantom ─────────────────────────────────────
    fprintf('[2/6] Building phantom...\n');
    phantom = build_phantom(cfg, mesh);

    % ── Step 4: Synthetic measurements ───────────────────────────────────
    fprintf('[3/6] Generating synthetic measurements (forward problem)...\n');
    M_measured = generate_measurements(mesh, phantom, cfg);

    % ── Step 5: LSQ reconstruction ────────────────────────────────────────
    fprintf('[4/6] Running Tikhonov regularised least-squares...\n');
    mu_a_lsq = lsq_reconstruction(mesh, phantom.mu_sp, M_measured, cfg);

    % ── Step 6: GA refinement ─────────────────────────────────────────────
    fprintf('[5/6] Refining with genetic algorithm...\n');
    mu_a_ga = ga_refine_mu_a(mesh, phantom.mu_sp, M_measured, mu_a_lsq, cfg);

    % ── Step 7: Alpha-trimmed mean filter ────────────────────────────────
    fprintf('[6/6] Applying alpha-trimmed mean filter...\n');
    mu_a_final = alpha_trim_filter(mesh, mu_a_ga, cfg);

    % ── Metrics & Figures ────────────────────────────────────────────────
    compute_metrics(phantom.mu_a_true, mu_a_lsq, mu_a_ga, mu_a_final, mesh);
    plot_results(phantom.mu_a_true, mu_a_lsq, mu_a_ga, mu_a_final, mesh, phantomID);

    % ── Save ─────────────────────────────────────────────────────────────
    if ~exist('results','dir'), mkdir('results'); end
    save(sprintf('results/recon_%s.mat', phantomID), ...
         'phantom','mesh','mu_a_lsq','mu_a_ga','mu_a_final','cfg');
    fprintf('\nDone.  Results saved → results/recon_%s.mat\n\n', phantomID);
end


%% =========================================================================
%  SECTION 1 — CONFIGURATION
%% =========================================================================
function cfg = get_config(phantomID)
% Returns the full parameter struct.  All values taken directly from the paper.

    % ── Shared solver parameters ─────────────────────────────────────────
    cfg.lambda             = 6e-6;   % Tikhonov λ  (paper p.5, Section 4.1)
    cfg.lsq_maxIter        = 20;     % outer Newton iterations
    cfg.lsq_tol            = 1e-6;   % relative cost convergence

    % GA parameters (paper Section 2.2.2 and p.6)
    cfg.ga.popSize         = 150;    % population size
    cfg.ga.maxGen          = 500;    % maximum generations
    cfg.ga.migrateAfterGen = 25;     % migration period
    cfg.ga.migrateFrac     = 0.80;   % 80% old population migrates
    cfg.ga.fitTol          = 1e-5;   % cumulative fitness change limit
    cfg.ga.upperMuA        = 0.8;    % upper bound  (mm^-1)
    cfg.ga.refineThresh    = 0.50;   % >50% of max μa  (paper Section 2.2.2)
    cfg.ga.refineTopPct    = 0.30;   % OR top 30% coefficients

    % Filter (paper p.6)
    cfg.filter.maskSize    = 5;      % 5×5 neighbourhood
    cfg.filter.alpha       = 20;     % trim α/2=10 from each tail

    % FEM
    cfg.A_hat              = 2.737;  % Fresnel reflection, tissue n=1.4 (paper p.2)
    cfg.meshN              = 300;    % target ~300 triangular elements

    % ── Phantom-specific parameters ──────────────────────────────────────
    switch upper(phantomID)

        case 'P2'   % First simulation phantom — single circular inclusion
            % Paper Section 4.1, Fig.4
            cfg.domainR    = 80;       % mm
            cfg.nSrc       = 16;
            cfg.nDet       = 16;
            cfg.bg_mu_a    = 0.025;    % mm^-1
            cfg.bg_mu_sp   = 2.0;      % mm^-1
            cfg.inclusions = struct( ...
                'shape', {{'circle'}}, ...
                'cx',    {{20}},  'cy',   {{-20}}, ...
                'r',     {{20}},  'r2',   {{20}}, ...
                'mu_a',  {{0.2}});

        case 'P3'   % Third simulation phantom — circle + ellipse
            % Paper Section 4.1, Fig.6
            cfg.domainR    = 80;
            cfg.nSrc       = 16;
            cfg.nDet       = 16;
            cfg.bg_mu_a    = 0.025;
            cfg.bg_mu_sp   = 2.0;
            cfg.inclusions = struct( ...
                'shape', {{'circle','ellipse'}}, ...
                'cx',    {{-25,  28}}, 'cy',  {{-25,  28}}, ...
                'r',     {{12.5, 20}}, 'r2',  {{12.5, 12.5}}, ...
                'mu_a',  {{0.2,  0.2}});

        case 'P4'   % Fourth simulation phantom — two circles, diff μa
            % Paper Section 4.1, Fig.7
            cfg.domainR    = 80;
            cfg.nSrc       = 16;
            cfg.nDet       = 16;
            cfg.bg_mu_a    = 0.025;
            cfg.bg_mu_sp   = 2.0;
            cfg.inclusions = struct( ...
                'shape', {{'circle','circle'}}, ...
                'cx',    {{22,  -28}}, 'cy',  {{-22,  34}}, ...
                'r',     {{15,   15}}, 'r2',  {{15,   15}}, ...
                'mu_a',  {{0.2,  0.3}});

        case 'EXP'  % Fifth phantom — matches experimental agarose setup
            % Paper Section 4.1, Fig.8  /  Section 3
            cfg.domainR    = 25;       % 25 mm radius (paper Section 3)
            cfg.nSrc       = 7;
            cfg.nDet       = 7;
            cfg.bg_mu_a    = 0.056;    % agarose (paper Section 3)
            cfg.bg_mu_sp   = 5.0;
            cfg.inclusions = struct( ...
                'shape', {{'circle','circle'}}, ...
                'cx',    {{0,   6}},  'cy',  {{10, -10}}, ...
                'r',     {{4,   3.5}},'r2',  {{4,   3.5}}, ...
                'mu_a',  {{0.52, 0.52}});

        otherwise
            error('Unknown phantomID "%s". Choose: P2  P3  P4  EXP', phantomID);
    end

    cfg.phantomID = upper(phantomID);
end


%% =========================================================================
%  SECTION 2 — FEM MESH  (Delaunay triangulation, ~300 elements)
%  Paper: "Delaunay triangulation with simplex triangular elements …
%          cross-section divided into around 300 triangular finite elements"
%% =========================================================================
function mesh = generate_mesh(cfg)

    R   = cfg.domainR;

    % ── Interior point cloud ─────────────────────────────────────────────
    nInterior = 140;   % → yields ~280-320 Delaunay triangles
    rng(42, 'twister');
    pts_int = zeros(nInterior, 2);
    count   = 0;
    tries   = 0;
    while count < nInterior && tries < 2e5
        x = (2*rand-1)*R;
        y = (2*rand-1)*R;
        if x^2 + y^2 < (0.92*R)^2
            count = count + 1;
            pts_int(count,:) = [x, y];
        end
        tries = tries + 1;
    end
    pts_int = pts_int(1:count,:);

    % ── Boundary ring ────────────────────────────────────────────────────
    nBnd      = 48;
    theta_bnd = linspace(0, 2*pi, nBnd+1)';
    theta_bnd(end) = [];
    bnd_pts   = R * [cos(theta_bnd), sin(theta_bnd)];

    % ── Delaunay triangulation ───────────────────────────────────────────
    all_pts = [bnd_pts; pts_int];
    DT      = delaunayTriangulation(all_pts(:,1), all_pts(:,2));
    tri_all = DT.ConnectivityList;

    % Remove elements whose centroid is outside the domain circle
    cx_t = mean(all_pts(tri_all(:,1),1) + ...
                all_pts(tri_all(:,2),1) + ...
                all_pts(tri_all(:,3),1), 2) / 1;   % already /3 below
    cx_t = (all_pts(tri_all(:,1),1) + ...
             all_pts(tri_all(:,2),1) + ...
             all_pts(tri_all(:,3),1)) / 3;
    cy_t = (all_pts(tri_all(:,1),2) + ...
             all_pts(tri_all(:,2),2) + ...
             all_pts(tri_all(:,3),2)) / 3;
    keep = (cx_t.^2 + cy_t.^2) <= R^2;
    tri  = tri_all(keep, :);

    mesh.nodes  = all_pts;
    mesh.tri    = tri;
    mesh.nNode  = size(all_pts, 1);
    mesh.nElem  = size(tri, 1);
    mesh.R      = R;
    mesh.bndIdx = (1:nBnd)';   % first nBnd rows of all_pts are the boundary

    % ── Source & detector positions (alternating, equal spacing) ─────────
    % Paper: "sources and detectors placed alternately along the
    %         circumference of the imaging plane with equal spacing"
    nSrc  = cfg.nSrc;
    nDet  = cfg.nDet;
    nSD   = nSrc + nDet;
    theta_sd = (0:nSD-1)' * (2*pi/nSD);
    all_SD   = R * [cos(theta_sd), sin(theta_sd)];
    src_rows = 1:2:(2*nSrc-1);   % odd positions
    det_rows = 2:2:(2*nDet);     % even positions
    mesh.src = all_SD(src_rows(1:nSrc), :);
    mesh.det = all_SD(det_rows(1:nDet), :);

    fprintf('   Mesh: %d nodes, %d elements\n', mesh.nNode, mesh.nElem);
end


%% =========================================================================
%  SECTION 3 — PHANTOM  (ground-truth optical property map)
%% =========================================================================
function phantom = build_phantom(cfg, mesh)

    nElem      = mesh.nElem;
    mu_a_true  = cfg.bg_mu_a  * ones(nElem, 1);
    mu_sp      = cfg.bg_mu_sp * ones(nElem, 1);

    % Element centroids
    cx_e = (mesh.nodes(mesh.tri(:,1),1) + ...
             mesh.nodes(mesh.tri(:,2),1) + ...
             mesh.nodes(mesh.tri(:,3),1)) / 3;
    cy_e = (mesh.nodes(mesh.tri(:,1),2) + ...
             mesh.nodes(mesh.tri(:,2),2) + ...
             mesh.nodes(mesh.tri(:,3),2)) / 3;

    inc  = cfg.inclusions;
    nInc = numel(inc.shape);
    for k = 1:nInc
        switch lower(inc.shape{k})
            case 'circle'
                inside = (cx_e - inc.cx{k}).^2 + ...
                         (cy_e - inc.cy{k}).^2  <= inc.r{k}^2;
            case 'ellipse'
                a = inc.r{k};   % semi-major
                b = inc.r2{k};  % semi-minor
                inside = (cx_e - inc.cx{k}).^2 / a^2 + ...
                         (cy_e - inc.cy{k}).^2 / b^2 <= 1;
            otherwise
                error('Unknown shape: %s', inc.shape{k});
        end
        mu_a_true(inside) = inc.mu_a{k};
    end

    phantom.mu_a_true = mu_a_true;
    phantom.mu_sp     = mu_sp;
    phantom.D         = 1 ./ (3 .* (mu_a_true + mu_sp));
end


%% =========================================================================
%  SECTION 4 — FORWARD SOLVER
%  Steady-state diffusion equation, P1 FEM, Galerkin WR, Robin BCs.
%  Paper Eq.(1): -∇·(D∇Φ) + μa Φ = S
%  Robin BC:     Φ + 2·D·Â·(n̂·∇Φ) = 0
%% =========================================================================
function [Phi, det_I] = forward_cw_dot(mesh, mu_a, mu_sp, src_pos, cfg)

    nNode = mesh.nNode;
    nElem = mesh.nElem;
    nodes = mesh.nodes;
    tri   = mesh.tri;
    A_hat = cfg.A_hat;

    D_elem = 1 ./ (3 .* (mu_a + mu_sp));

    % ── Assemble global FEM matrix ────────────────────────────────────────
    % K_e (diffusion) + M_e (absorption) per element
    iIdx = zeros(9*nElem, 1);
    jIdx = zeros(9*nElem, 1);
    vVal = zeros(9*nElem, 1);
    ptr  = 0;

    for e = 1:nElem
        nid = tri(e,:);           % [1×3] global node indices
        xy  = nodes(nid, :);      % [3×2]

        x1=xy(1,1); y1=xy(1,2);
        x2=xy(2,1); y2=xy(2,2);
        x3=xy(3,1); y3=xy(3,2);

        b    = [y2-y3; y3-y1; y1-y2];   % [3×1] shape-fn y-derivatives ×2Area
        c    = [x3-x2; x1-x3; x2-x1];   % [3×1] shape-fn x-derivatives ×2Area
        Area = 0.5*abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1));
        if Area < 1e-15, continue; end

        % Stiffness (diffusion)
        Ke = (D_elem(e) / (4*Area)) * (b*b' + c*c');
        % Mass (absorption)
        Me = (mu_a(e) * Area / 12) * (eye(3) + ones(3));
        Ae = Ke + Me;

        for i = 1:3
            for j = 1:3
                ptr = ptr + 1;
                iIdx(ptr) = nid(i);
                jIdx(ptr) = nid(j);
                vVal(ptr) = Ae(i,j);
            end
        end
    end

    A_global = sparse(iIdx(1:ptr), jIdx(1:ptr), vVal(1:ptr), nNode, nNode);

    % ── Robin boundary conditions ─────────────────────────────────────────
    % Edge contribution: (1/(2·Â)) ∫ φ_i φ_j ds = L/6·(1/(2·Â))·[2 1;1 2]
    bndIdx = mesh.bndIdx;
    nBnd   = numel(bndIdx);
    for k = 1:nBnd
        n1 = bndIdx(k);
        n2 = bndIdx(mod(k, nBnd)+1);
        L  = norm(nodes(n2,:) - nodes(n1,:));
        Be = (L / (12 * A_hat)) * [2 1; 1 2];
        A_global(n1,n1) = A_global(n1,n1) + Be(1,1);
        A_global(n1,n2) = A_global(n1,n2) + Be(1,2);
        A_global(n2,n1) = A_global(n2,n1) + Be(2,1);
        A_global(n2,n2) = A_global(n2,n2) + Be(2,2);
    end

    % ── Source (point source → nearest mesh node) ─────────────────────────
    d2 = (nodes(:,1)-src_pos(1)).^2 + (nodes(:,2)-src_pos(2)).^2;
    [~, src_node] = min(d2);
    b_rhs = zeros(nNode, 1);
    b_rhs(src_node) = 1.0;

    % ── Solve  A·Φ = b ────────────────────────────────────────────────────
    Phi = A_global \ b_rhs;

    % ── Detector intensities (barycentric interpolation) ──────────────────
    nDet  = size(mesh.det, 1);
    det_I = zeros(nDet, 1);
    for d = 1:nDet
        det_I(d) = mesh_interp(nodes, tri, Phi, mesh.det(d,:));
    end
    det_I = max(det_I, 1e-30);
end

% ── Barycentric interpolation of FEM solution at point pt ─────────────────
function val = mesh_interp(nodes, tri, Phi, pt)
    val = 0;
    for e = 1:size(tri,1)
        n  = tri(e,:);
        xy = nodes(n,:);
        A  = [xy(2,:)-xy(1,:); xy(3,:)-xy(1,:)];
        r  = pt - xy(1,:);
        try
            lam = A' \ r';
        catch
            continue
        end
        l1 = lam(1); l2 = lam(2); l0 = 1-l1-l2;
        if l0 >= -1e-9 && l1 >= -1e-9 && l2 >= -1e-9
            val = l0*Phi(n(1)) + l1*Phi(n(2)) + l2*Phi(n(3));
            return
        end
    end
    % Fallback: nearest node
    d2 = (nodes(:,1)-pt(1)).^2 + (nodes(:,2)-pt(2)).^2;
    [~,nn] = min(d2);
    val = Phi(nn);
end


%% =========================================================================
%  SECTION 5 — GENERATE MEASUREMENTS
%  Solve forward on true phantom → synthetic log-intensity data
%% =========================================================================
function M_measured = generate_measurements(mesh, phantom, cfg)

    nSrc = cfg.nSrc;
    nDet = cfg.nDet;
    M_measured = zeros(nDet, nSrc);

    for s = 1:nSrc
        [~, det_I] = forward_cw_dot(mesh, phantom.mu_a_true, ...
                                     phantom.mu_sp, mesh.src(s,:), cfg);
        M_measured(:,s) = log(det_I);
    end
    fprintf('   %d sources × %d detectors = %d measurements\n', ...
            nSrc, nDet, nSrc*nDet);
end


%% =========================================================================
%  SECTION 6 — JACOBIAN  (perturbation method)
%  Paper Section 2.2.1: "the Jacobian has been computed using the
%  perturbation method"
%% =========================================================================
function J = compute_jacobian(mesh, mu_a, mu_sp, M0_pred, cfg)

    nElem = mesh.nElem;
    nSrc  = cfg.nSrc;
    nDet  = cfg.nDet;
    nMeas = nDet * nSrc;

    delta = max(1e-7, 1e-5 * max(abs(mu_a)));
    J     = zeros(nMeas, nElem);

    for e = 1:nElem
        mu_a_p    = mu_a;
        mu_a_p(e) = mu_a(e) + delta;

        M_p = zeros(nDet, nSrc);
        for s = 1:nSrc
            [~, di] = forward_cw_dot(mesh, mu_a_p, mu_sp, mesh.src(s,:), cfg);
            M_p(:,s) = log(di);
        end
        J(:,e) = (M_p(:) - M0_pred(:)) / delta;
    end
end


%% =========================================================================
%  SECTION 7 — LSQ RECONSTRUCTION
%  Paper Eq.(4):  [J^T J + λI] Δμ = J^T ΔM   (Tikhonov, λ = 6×10^-6)
%% =========================================================================
function mu_a = lsq_reconstruction(mesh, mu_sp, M_measured, cfg)

    nElem   = mesh.nElem;
    lambda  = cfg.lambda;
    nSrc    = cfg.nSrc;
    nDet    = cfg.nDet;
    M_vec   = M_measured(:);

    % Initial guess: uniform background
    mu_a = cfg.bg_mu_a * ones(nElem, 1);

    prev_cost = Inf;
    for iter = 1:cfg.lsq_maxIter

        % Forward predictions at all sources
        M_pred = zeros(nDet, nSrc);
        for s = 1:nSrc
            [~, di] = forward_cw_dot(mesh, mu_a, mu_sp, mesh.src(s,:), cfg);
            M_pred(:,s) = log(di);
        end

        dM   = M_vec - M_pred(:);
        cost = norm(dM)^2;
        fprintf('   LSQ iter %2d  ||dM|| = %.4e\n', iter, sqrt(cost));

        if abs(prev_cost - cost) / (abs(prev_cost) + 1e-15) < cfg.lsq_tol
            fprintf('   LSQ converged at iteration %d\n', iter);
            break
        end
        prev_cost = cost;

        % Jacobian
        J = compute_jacobian(mesh, mu_a, mu_sp, M_pred, cfg);

        % Tikhonov update: Δμ = [J'J + λI]^{-1} J' ΔM
        A     = J'*J + lambda * eye(nElem);
        b     = J'*dM;
        dmu_a = A \ b;

        mu_a = mu_a + dmu_a;
        mu_a = max(cfg.bg_mu_a * 0.1,  mu_a);
        mu_a = min(cfg.ga.upperMuA,    mu_a);
    end
    fprintf('   LSQ done.  μa ∈ [%.4f, %.4f] mm^-1\n', min(mu_a), max(mu_a));
end


%% =========================================================================
%  SECTION 8 — GENETIC ALGORITHM REFINEMENT
%  Paper Section 2.2.2:
%   • Population 150, max 500 gen, migrate every 25 gen (80% of old pop)
%   • Fitness: θ = ||Ma − f(x')||²
%   • Refine elements with μa > 50% max  OR  top 30% coefficients
%   • Upper bound 0.8 mm^-1
%% =========================================================================
function mu_a_out = ga_refine_mu_a(mesh, mu_sp, M_measured, mu_a_init, cfg)

    nElem  = mesh.nElem;
    nSrc   = cfg.nSrc;
    nDet   = cfg.nDet;
    M_vec  = M_measured(:);

    mu_a_out = mu_a_init;

    % ── Select ROI elements ───────────────────────────────────────────────
    % "values greater than 50% of max OR top 30%, whichever is maximum"
    thresh_50 = 0.50 * max(mu_a_init);
    mask_50   = mu_a_init > thresh_50;

    [~, sidx]  = sort(mu_a_init, 'descend');
    n_top30    = max(1, round(cfg.ga.refineTopPct * nElem));
    mask_top30 = false(nElem, 1);
    mask_top30(sidx(1:n_top30)) = true;

    roi   = mask_50 | mask_top30;
    ridx  = find(roi);
    nVar  = numel(ridx);

    fprintf('   GA ROI: %d / %d elements (%.0f%%)\n', ...
            nVar, nElem, 100*nVar/nElem);
    if nVar == 0, return; end

    lb = min(mu_a_init(ridx));
    ub = cfg.ga.upperMuA;

    % ── Initialise population from LSQ + small Gaussian noise ─────────────
    popSz  = cfg.ga.popSize;        % 150
    maxGen = cfg.ga.maxGen;         % 500
    migPer = cfg.ga.migrateAfterGen;% 25
    migFr  = cfg.ga.migrateFrac;    % 0.80
    fitTol = cfg.ga.fitTol;         % 1e-5

    rng(1, 'twister');
    pop  = repmat(mu_a_init(ridx)', popSz, 1);   % [popSz × nVar]
    pop  = pop + 0.1*(ub-lb) * randn(popSz, nVar);
    pop  = max(lb, min(ub, pop));

    % ── Fitness evaluation helper ─────────────────────────────────────────
    function f = fitness(chromosome)
        mu_test = mu_a_out;
        mu_test(ridx) = chromosome(:);
        Mpred = zeros(nDet, nSrc);
        for ss = 1:nSrc
            [~,di] = forward_cw_dot(mesh, mu_test, mu_sp, mesh.src(ss,:), cfg);
            Mpred(:,ss) = log(di);
        end
        f = sum((M_vec - Mpred(:)).^2);
    end

    % Evaluate initial population
    fit = arrayfun(@(i) fitness(pop(i,:)), 1:popSz)';

    [bestFit, bi] = min(fit);
    bestChrom     = pop(bi,:);
    prevBest      = Inf;
    stallCnt      = 0;

    % ── Main GA loop ──────────────────────────────────────────────────────
    for gen = 1:maxGen

        % Tournament selection (size 3)
        newPop = zeros(popSz, nVar);
        for i = 1:popSz
            cands = randperm(popSz, 3);
            [~,wi] = min(fit(cands));
            newPop(i,:) = pop(cands(wi),:);
        end

        % Single-point crossover  (Pc = 0.8)
        for i = 1:2:popSz-1
            if rand < 0.8 && nVar > 1
                pt = randi(nVar-1);
                tmp = newPop(i, pt+1:end);
                newPop(i,   pt+1:end) = newPop(i+1, pt+1:end);
                newPop(i+1, pt+1:end) = tmp;
            end
        end

        % Gaussian mutation  (Pm = 0.02)
        mutMask = rand(popSz, nVar) < 0.02;
        newPop(mutMask) = newPop(mutMask) + ...
                          0.02*(ub-lb) * randn(sum(mutMask(:)),1);
        newPop = max(lb, min(ub, newPop));

        % Migration: every migPer generations, best migFr replace worst
        if mod(gen, migPer) == 0
            nMig = round(migFr * popSz);
            [~, wIdx] = sort(fit,  'descend');
            [~, bIdx] = sort(fit,  'ascend');
            newPop(wIdx(1:nMig),:) = pop(bIdx(1:nMig),:);
        end

        pop = newPop;
        fit = arrayfun(@(i) fitness(pop(i,:)), 1:popSz)';

        [curBest, ci] = min(fit);
        if curBest < bestFit
            bestFit   = curBest;
            bestChrom = pop(ci,:);
        end

        % Stall / convergence check
        if abs(prevBest - bestFit) < fitTol
            stallCnt = stallCnt + 1;
        else
            stallCnt = 0;
        end
        prevBest = bestFit;
        if stallCnt >= 5
            fprintf('   GA converged at gen %d  fitness=%.4e\n', gen, bestFit);
            break
        end
        if mod(gen,50) == 0
            fprintf('   GA gen %3d/%d  best=%.4e\n', gen, maxGen, bestFit);
        end
    end

    mu_a_out(ridx) = bestChrom;
    mu_a_out = max(cfg.bg_mu_a*0.1, min(cfg.ga.upperMuA, mu_a_out));
    fprintf('   GA done.  μa ∈ [%.4f, %.4f] mm^-1\n', ...
            min(mu_a_out), max(mu_a_out));
end


%% =========================================================================
%  SECTION 9 — ALPHA-TRIMMED MEAN FILTER
%  Paper Section 2.2.2: mask 5×5, α=20 → trim 10 from each tail
%% =========================================================================
function mu_a_f = alpha_trim_filter(mesh, mu_a, cfg)

    mSz   = cfg.filter.maskSize;   % 5
    alpha = cfg.filter.alpha;      % 20
    nTrim = floor(alpha / 2);      % 10
    half  = floor(mSz / 2);        % 2
    R     = mesh.R;

    % Element centroids
    cx_e = (mesh.nodes(mesh.tri(:,1),1) + ...
             mesh.nodes(mesh.tri(:,2),1) + ...
             mesh.nodes(mesh.tri(:,3),1)) / 3;
    cy_e = (mesh.nodes(mesh.tri(:,1),2) + ...
             mesh.nodes(mesh.tri(:,2),2) + ...
             mesh.nodes(mesh.tri(:,3),2)) / 3;

    % Rasterise onto 64×64 grid
    nG   = 64;
    xv   = linspace(-R, R, nG);
    yv   = linspace(-R, R, nG);
    [Xg, Yg] = meshgrid(xv, yv);

    F    = scatteredInterpolant(cx_e, cy_e, mu_a, 'natural', 'nearest');
    grid = F(Xg, Yg);
    out  = Xg.^2 + Yg.^2 > R^2;
    grid(out) = 0;

    % Apply alpha-trimmed mean filter
    gf = grid;
    for r = 1:nG
        for c = 1:nG
            if out(r,c), continue; end
            r1 = max(1,r-half); r2 = min(nG,r+half);
            c1 = max(1,c-half); c2 = min(nG,c+half);
            vals = sort(grid(r1:r2, c1:c2));
            vals = vals(:);
            nv   = numel(vals);
            tr   = min(nTrim, floor(nv/2)-1);
            if tr < 0, tr = 0; end
            gf(r,c) = mean(vals(tr+1 : nv-tr));
        end
    end

    % Read back to FEM element centroids
    xIn = Xg(~out); yIn = Yg(~out); vIn = gf(~out);
    F2  = scatteredInterpolant(xIn, yIn, vIn, 'natural', 'nearest');
    mu_a_f = F2(cx_e, cy_e);
    mu_a_f = max(cfg.bg_mu_a * 0.1, mu_a_f);
end


%% =========================================================================
%  SECTION 10 — PERFORMANCE METRICS
%  Paper Section 4.4 & Table 1: MSE, nRMSE, OCE, observed contrast Co
%% =========================================================================
function compute_metrics(mu_a_true, mu_a_lsq, mu_a_ga, mu_a_final, mesh)

    cx_e = (mesh.nodes(mesh.tri(:,1),1) + ...
             mesh.nodes(mesh.tri(:,2),1) + ...
             mesh.nodes(mesh.tri(:,3),1)) / 3;
    cy_e = (mesh.nodes(mesh.tri(:,1),2) + ...
             mesh.nodes(mesh.tri(:,2),2) + ...
             mesh.nodes(mesh.tri(:,3),2)) / 3;

    fprintf('\n── Performance Metrics (paper Table 1) ──────────────────\n');
    labels = {'LSQ only        ', 'LSQ + GA        ', 'LSQ + GA + Filter'};
    maps   = {mu_a_lsq, mu_a_ga, mu_a_final};

    % Ground-truth inclusion mask
    inc_true = mu_a_true > 0.50 * max(mu_a_true);
    bg_true  = ~inc_true;

    for k = 1:3
        mu_e = maps{k};
        MSE  = mean((mu_a_true - mu_e).^2);
        rng_e = max(mu_e) - min(mu_e);
        nRMSE = sqrt(MSE) / (rng_e + 1e-15);

        % Object centroid error (OCE)
        inc_e = mu_e > 0.50 * max(mu_e);
        if any(inc_e)
            w = mu_e(inc_e);
            cx_est = dot(w, cx_e(inc_e)) / sum(w);
            cy_est = dot(w, cy_e(inc_e)) / sum(w);
        else
            cx_est = 0; cy_est = 0;
        end
        if any(inc_true)
            wt = mu_a_true(inc_true);
            cx_tr = dot(wt, cx_e(inc_true)) / sum(wt);
            cy_tr = dot(wt, cy_e(inc_true)) / sum(wt);
        else
            cx_tr = 0; cy_tr = 0;
        end
        OCE = sqrt((cx_est-cx_tr)^2 + (cy_est-cy_tr)^2);

        % Observed contrast Co (paper Section 4.4)
        dI_e = mean(mu_e(inc_true)) - mean(mu_e(bg_true));
        dB_e = mean(mu_e(bg_true));
        dI_t = mean(mu_a_true(inc_true)) - mean(mu_a_true(bg_true));
        dB_t = mean(mu_a_true(bg_true));
        if dB_e>0 && dI_e>0 && dB_t>0 && dI_t>0
            Co_dB   = 20*log10(dI_e / dB_e);
            Co_t_dB = 20*log10(dI_t / dB_t);
            Co_pct  = 100 * Co_dB / (abs(Co_t_dB)+1e-15);
        else
            Co_pct = 0;
        end

        fprintf('  %s  MSE=%.4e  nRMSE=%.4f  OCE=%.3f mm  Co=%.1f%%\n', ...
                labels{k}, MSE, nRMSE, OCE, Co_pct);
    end
    fprintf('─────────────────────────────────────────────────────────\n\n');
end


%% =========================================================================
%  SECTION 11 — PLOTS
%  Four-panel figure: (a) True  (b) LSQ  (c) LSQ+GA  (d) +Filter
%  Matches paper Figures 4–8.
%% =========================================================================
function plot_results(mu_a_true, mu_a_lsq, mu_a_ga, mu_a_final, mesh, phantomID)

    R     = mesh.R;
    maps  = {mu_a_true, mu_a_lsq, mu_a_ga, mu_a_final};
    titles = {'(a) True \mu_a', ...
              '(b) Least-Squares', ...
              '(c) LSQ + GA', ...
              '(d) + \alpha-filter'};
    cmax  = max(mu_a_true) * 1.05;

    fig = figure('Name', sprintf('DOT Recon – %s', phantomID), ...
                 'Position', [80 80 1200 280]);

    circ_t = linspace(0, 2*pi, 300);
    cx_circ = R*cos(circ_t);
    cy_circ = R*sin(circ_t);

    for k = 1:4
        ax = subplot(1,4,k);
        patch('Faces', mesh.tri, 'Vertices', mesh.nodes, ...
              'FaceVertexCData', maps{k}, ...
              'FaceColor','flat', 'EdgeColor','none');
        colormap(ax, jet);
        clim([0, cmax]);
        colorbar('FontSize',7);
        hold on;
        plot(cx_circ, cy_circ, 'k-', 'LineWidth',1.2);
        if k == 1
            plot(mesh.src(:,1),mesh.src(:,2),'w^','MarkerSize',5,'MarkerFaceColor','w');
            plot(mesh.det(:,1),mesh.det(:,2),'wo','MarkerSize',4,'MarkerFaceColor','y');
        end
        axis equal tight;
        xlim([-R R]); ylim([-R R]);
        title(titles{k},'FontSize',9,'Interpreter','tex');
        xlabel('x (mm)','FontSize',8);
        ylabel('y (mm)','FontSize',8);
        set(ax,'FontSize',8);
    end

    sgtitle(sprintf('CW-DOT Hybrid Reconstruction — Phantom %s', phantomID), ...
            'FontSize',11,'FontWeight','bold');

    if ~exist('results','dir'), mkdir('results'); end
    saveas(fig, sprintf('results/recon_%s.png', phantomID));
    fprintf('   Figure saved → results/recon_%s.png\n', phantomID);
end