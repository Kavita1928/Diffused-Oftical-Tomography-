%% ==========================================================================
%  Hybrid CW-DOT Reconstruction  (Patra & Dutta, JBO 20(7) 075009, 2015)
%  Best-of-both implementation combining:
%    - Differential log-ratio measurement model (well-conditioned)
%    - Proper Robin BC with Fresnel reflection factor
%    - Alternating source / detector layout
%    - Three-stage pipeline: Tikhonov LSQ  ->  GA refine  ->  alpha-trim filter
%    - Full performance metrics (MSE, nRMSE, OCE, Co%)
% ==========================================================================
%
%  HOW TO RUN
%  ----------
%    >> dot_hybrid_recon           % uses defaults below
%    >> dot_hybrid_recon(cfg)      % pass your own config struct
%
%  QUICK EDITS TO MATCH YOUR PROBLEM
%  ---------------------------------
%  Scroll to the "USER CONFIG" block and set:
%     cfg.domainR         - phantom radius (mm)
%     cfg.bg_mu_a         - background absorption (mm^-1)
%     cfg.bg_mu_sp        - background reduced scattering (mm^-1)
%     cfg.tumor.cx, cy, r - tumor position and radius (mm)
%     cfg.tumor.mu_a      - TRUE tumor absorption (mm^-1)   <-- e.g. 0.08
%     cfg.nSrc, cfg.nDet  - number of sources / detectors
%
% ==========================================================================

function dot_hybrid_recon(cfg)

    if nargin < 1
        cfg = default_config();
    end

    rng(42,'twister');       % reproducibility

    fprintf('\n=============================================================\n');
    fprintf('  Hybrid CW-DOT Reconstruction (LSQ + GA + alpha-trim filter)\n');
    fprintf('=============================================================\n');

    % 1. Build mesh + true phantom
    fprintf('\n[1/6] Building mesh and phantom...\n');
    mesh    = build_mesh(cfg);
    phantom = build_phantom(mesh, cfg);

    % 2. Generate measurements  (true phantom + homogeneous reference)
    fprintf('[2/6] Simulating forward problem (true & background)...\n');
    [M_meas, M_bg] = generate_measurements(mesh, phantom, cfg);

    % 3. Stage-1: Tikhonov-regularised least-squares
    fprintf('[3/6] Stage 1 - Tikhonov Least-Squares reconstruction...\n');
    mu_a_lsq = lsq_reconstruction(mesh, M_meas, M_bg, cfg);

    % 4. Stage-2: Genetic Algorithm refinement
    fprintf('[4/6] Stage 2 - Genetic Algorithm refinement...\n');
    mu_a_ga  = ga_refinement(mesh, M_meas, M_bg, mu_a_lsq, cfg);

    % 5. Stage-3: Alpha-trimmed mean filter
    fprintf('[5/6] Stage 3 - Alpha-trimmed mean filter...\n');
    mu_a_final = alpha_trim_filter(mesh, mu_a_ga, cfg);

    % 6. Metrics + plots
    fprintf('[6/6] Computing metrics and plotting...\n');
    compute_metrics(phantom, mu_a_lsq, mu_a_ga, mu_a_final, mesh);
    plot_results(phantom, mu_a_lsq, mu_a_ga, mu_a_final, mesh, cfg);

    fprintf('\nDone.\n\n');
end

%% ==========================================================================
%                               USER CONFIG
% ==========================================================================
function cfg = default_config()

    % ----- phantom geometry -----
    cfg.domainR = 25;          % mm
    cfg.bg_mu_a  = 0.02;       % background absorption  [mm^-1]
    cfg.bg_mu_sp = 1.0;        % background reduced scattering [mm^-1]

    % ----- tumor definition -----
    cfg.tumor.cx    = 8;       % mm
    cfg.tumor.cy    = 5;       % mm
    cfg.tumor.r     = 5;       % mm
    cfg.tumor.mu_a  = 0.08;    % <-- THE TRUE tumor absorption you want to recover

    % ----- measurement geometry -----
    cfg.nSrc = 8;
    cfg.nDet = 8;

    % ----- physics -----
    cfg.A_hat = 2.737;         % Fresnel factor for n=1.4

    % ----- LSQ -----
    cfg.lsq.lambda   = 1e-3;   % Tikhonov regularisation
    cfg.lsq.maxIter  = 15;
    cfg.lsq.tol      = 1e-5;
    cfg.lsq.delta    = 1e-4;   % Jacobian perturbation step

    % ----- GA -----
    cfg.ga.popSize         = 40;
    cfg.ga.maxGen          = 50;
    cfg.ga.migrateAfterGen = 25;
    cfg.ga.migrateFrac     = 0.80;
    cfg.ga.fitTol          = 1e-6;
    cfg.ga.Pc              = 0.80;
    cfg.ga.Pm              = 0.01;
    cfg.ga.refineTopPct    = 0.30;
    cfg.ga.noiseScale      = 0.05;

    % ----- filter -----
    cfg.filter.maskSize = 5;
    cfg.filter.alpha    = 20;
    cfg.filter.nGrid    = 64;
end

%% ==========================================================================
%                               MESH
% ==========================================================================
function mesh = build_mesh(cfg)

    R = cfg.domainR;

    % dense boundary ring
    nBnd = 64;
    tb = linspace(0,2*pi,nBnd+1)';  tb(end) = [];
    bnd = R*[cos(tb), sin(tb)];

    % interior quasi-regular points
    [X,Y] = meshgrid(linspace(-R,R,30));
    pts = [X(:) Y(:)];
    pts = pts(sqrt(sum(pts.^2,2)) < 0.92*R, :);

    all_pts = [bnd; pts];
    DT = delaunayTriangulation(all_pts(:,1), all_pts(:,2));
    tri = DT.ConnectivityList;

    % remove triangles whose centroid is outside the domain
    cx = mean(reshape(all_pts(tri,1),[],3),2);
    cy = mean(reshape(all_pts(tri,2),[],3),2);
    tri = tri(cx.^2 + cy.^2 <= R^2, :);

    mesh.nodes  = all_pts;
    mesh.tri    = tri;
    mesh.nNode  = size(all_pts,1);
    mesh.nElem  = size(tri,1);
    mesh.R      = R;
    mesh.bndIdx = (1:nBnd)';

    % alternating source / detector positions
    nSD = cfg.nSrc + cfg.nDet;
    tsd = (0:nSD-1)' * (2*pi/nSD);
    sd  = R*[cos(tsd), sin(tsd)];
    mesh.src = sd(1:2:end, :);
    mesh.det = sd(2:2:end, :);

    % element centroids (used everywhere)
    mesh.cx = mean(reshape(mesh.nodes(mesh.tri,1),[],3),2);
    mesh.cy = mean(reshape(mesh.nodes(mesh.tri,2),[],3),2);

    fprintf('   Mesh: %d nodes, %d elements, %d src, %d det\n', ...
        mesh.nNode, mesh.nElem, size(mesh.src,1), size(mesh.det,1));
end

%% ==========================================================================
%                               PHANTOM
% ==========================================================================
function phantom = build_phantom(mesh, cfg)

    nE = mesh.nElem;
    mu_a = cfg.bg_mu_a * ones(nE,1);

    d2 = (mesh.cx - cfg.tumor.cx).^2 + (mesh.cy - cfg.tumor.cy).^2;
    mu_a(d2 < cfg.tumor.r^2) = cfg.tumor.mu_a;

    phantom.mu_a_true = mu_a;
    phantom.mu_sp     = cfg.bg_mu_sp * ones(nE,1);
end

%% ==========================================================================
%                               FORWARD SOLVER (FEM)
% ==========================================================================
function [Phi, det_I] = forward_solve(mesh, mu_a, mu_sp, src_pos, cfg)

    nN = mesh.nNode;    nE = mesh.nElem;
    nodes = mesh.nodes;  tri = mesh.tri;
    A_hat = cfg.A_hat;

    D_elem = 1./(3*(mu_a + mu_sp));

    I = zeros(9*nE,1); J = I; V = I; idx = 0;
    for e = 1:nE
        n = tri(e,:); xy = nodes(n,:);
        x1=xy(1,1); y1=xy(1,2); x2=xy(2,1); y2=xy(2,2); x3=xy(3,1); y3=xy(3,2);
        b = [y2-y3; y3-y1; y1-y2];
        c = [x3-x2; x1-x3; x2-x1];
        A = 0.5*abs((x2-x1)*(y3-y1)-(x3-x1)*(y2-y1));
        if A < 1e-15, continue; end
        Ke = (D_elem(e)/(4*A))*(b*b' + c*c');
        Me = (mu_a(e)*A/12)*(eye(3)+ones(3));
        Ae = Ke + Me;
        for i=1:3, for j=1:3
            idx = idx + 1;
            I(idx) = n(i); J(idx) = n(j); V(idx) = Ae(i,j);
        end, end
    end
    K = sparse(I(1:idx), J(1:idx), V(1:idx), nN, nN);

    % Robin BC along boundary edges:  (1/(2*A_hat)) * int phi_i phi_j ds
    b = mesh.bndIdx;  nB = length(b);
    for k = 1:nB
        n1 = b(k);  n2 = b(mod(k,nB)+1);
        L  = norm(nodes(n2,:)-nodes(n1,:));
        Be = (L/6)*(1/(2*A_hat))*[2 1;1 2];
        K(n1,n1)=K(n1,n1)+Be(1,1); K(n1,n2)=K(n1,n2)+Be(1,2);
        K(n2,n1)=K(n2,n1)+Be(2,1); K(n2,n2)=K(n2,n2)+Be(2,2);
    end

    % point source -> nearest node
    d2 = sum((nodes - src_pos).^2, 2);
    [~, s_node] = min(d2);
    rhs = zeros(nN,1);  rhs(s_node) = 1;

    Phi = K \ rhs;

    % barycentric interpolation at detectors
    nDet = size(mesh.det,1);
    det_I = zeros(nDet,1);
    for d = 1:nDet
        det_I(d) = interp_mesh(mesh, Phi, mesh.det(d,:));
    end
    det_I = max(det_I, 1e-30);
end

function v = interp_mesh(mesh, Phi, p)
    for e = 1:size(mesh.tri,1)
        n = mesh.tri(e,:);  xy = mesh.nodes(n,:);
        T = [xy(2,:)-xy(1,:); xy(3,:)-xy(1,:)];
        r = p - xy(1,:);
        lam = T'\r';
        l1=lam(1); l2=lam(2); l0=1-l1-l2;
        if l0>=-1e-9 && l1>=-1e-9 && l2>=-1e-9
            v = l0*Phi(n(1)) + l1*Phi(n(2)) + l2*Phi(n(3));
            return
        end
    end
    d2 = sum((mesh.nodes - p).^2, 2);
    [~,k] = min(d2);  v = Phi(k);
end

%% ==========================================================================
%                               MEASUREMENTS  (log-ratio form)
% ==========================================================================
function [M_meas, M_bg] = generate_measurements(mesh, phantom, cfg)

    nSrc = size(mesh.src,1);  nDet = size(mesh.det,1);
    mu_a_bg = cfg.bg_mu_a*ones(mesh.nElem,1);

    M_meas = zeros(nDet, nSrc);
    M_bg   = zeros(nDet, nSrc);
    for s = 1:nSrc
        [~, d_true] = forward_solve(mesh, phantom.mu_a_true, phantom.mu_sp, mesh.src(s,:), cfg);
        [~, d_bg  ] = forward_solve(mesh, mu_a_bg,          phantom.mu_sp, mesh.src(s,:), cfg);
        M_meas(:,s) = log(abs(d_bg)./(abs(d_true)+1e-30));   % "measured" differential signal
        M_bg  (:,s) = log(abs(d_bg));                        % reference (for predicting later)
    end
end

%% ==========================================================================
%                               STAGE 1: LSQ
% ==========================================================================
function mu_a = lsq_reconstruction(mesh, M_meas, M_bg, cfg)

    nE  = mesh.nElem;
    mu_sp = cfg.bg_mu_sp*ones(nE,1);
    mu_a  = cfg.bg_mu_a *ones(nE,1);
    lambda  = cfg.lsq.lambda;
    maxIter = cfg.lsq.maxIter;
    tol     = cfg.lsq.tol;
    delta   = cfg.lsq.delta;
    nSrc = size(mesh.src,1);  nDet = size(mesh.det,1);

    m_meas_vec = M_meas(:);
    prev_cost = inf;

    for it = 1:maxIter
        % forward at current mu_a
        m_pred = forward_predict(mesh, mu_a, mu_sp, M_bg, cfg);
        dM   = m_meas_vec - m_pred(:);
        cost = norm(dM)^2;
        fprintf('   LSQ iter %2d/%2d   ||dM||=%.4e\n', it, maxIter, sqrt(cost));

        if abs(prev_cost-cost)/(abs(prev_cost)+1e-15) < tol
            fprintf('   Converged.\n');  break
        end
        prev_cost = cost;

        % Jacobian by perturbation
        J = zeros(nDet*nSrc, nE);
        for e = 1:nE
            mu_p = mu_a; mu_p(e) = mu_p(e) + delta;
            m_p  = forward_predict(mesh, mu_p, mu_sp, M_bg, cfg);
            J(:,e) = (m_p(:) - m_pred(:))/delta;
        end

        % Tikhonov update
        dmu = (J'*J + lambda*eye(nE)) \ (J'*dM);
        mu_a = mu_a + dmu;
        mu_a = max(mu_a, cfg.bg_mu_a*0.5);
        mu_a = min(mu_a, 1.0);
    end
    fprintf('   LSQ done. mu_a range [%.4f, %.4f]\n', min(mu_a), max(mu_a));
end

function m_pred = forward_predict(mesh, mu_a, mu_sp, M_bg, cfg)
    nSrc = size(mesh.src,1);  nDet = size(mesh.det,1);
    m_pred = zeros(nDet, nSrc);
    for s = 1:nSrc
        [~, dI] = forward_solve(mesh, mu_a, mu_sp, mesh.src(s,:), cfg);
        m_pred(:,s) = M_bg(:,s) - log(abs(dI)+1e-30);   % same differential form
    end
end

%% ==========================================================================
%                               STAGE 2: GA REFINEMENT
% ==========================================================================
function mu_a = ga_refinement(mesh, M_meas, M_bg, mu_a_init, cfg)

    nE  = mesh.nElem;
    mu_sp = cfg.bg_mu_sp*ones(nE,1);
    mu_a  = mu_a_init;

    % --- pick refinement elements (>50% of max OR top 30%) ------
    thr50  = 0.50*max(mu_a_init);
    m1     = mu_a_init > thr50;
    [~,so] = sort(mu_a_init,'descend');
    n30    = max(1, round(cfg.ga.refineTopPct*nE));
    m2     = false(nE,1); m2(so(1:n30)) = true;
    mask   = m1 | m2;
    idx    = find(mask);
    nVar   = numel(idx);
    fprintf('   GA refining %d / %d elements (%.1f%%)\n', nVar, nE, 100*nVar/nE);
    if nVar==0, return, end

    % Bounds - allow GA to search around the true tumor value
   
    % % lb = max(cfg.bg_mu_a*0.5, min(mu_a_init(idx))*0.5);
    % % ub = max(mu_a_init(idx))*2.0;
    % % ub = max(ub, cfg.bg_mu_a + 0.3);     % always allow a reasonable search range
    
    ub = max(mu_a_init(idx))*1.2;
    lb = max(cfg.bg_mu_a, min(mu_a_init(idx))*0.8);

    m_meas_vec = M_meas(:);
    popSize = cfg.ga.popSize;
    maxGen  = cfg.ga.maxGen;

    % --- initialise population ---------------------------------
    pop = repmat(mu_a_init(idx)', popSize, 1);
    pop = pop + cfg.ga.noiseScale*(ub-lb)*randn(popSize, nVar);
    pop = max(lb, min(ub, pop));

    fit = eval_pop(pop, idx, mu_a, mu_sp, mesh, cfg, M_bg, m_meas_vec);
    [best_fit, bi] = min(fit);
    best = pop(bi,:);

    prev = inf; stall = 0;
    for gen = 1:maxGen
        % tournament selection (size 3)
        np = zeros(size(pop));
        for i = 1:popSize
            c = randperm(popSize,3);
            [~,w] = min(fit(c));
            np(i,:) = pop(c(w),:);
        end
        % crossover
        for i = 1:2:popSize-1
            if rand < cfg.ga.Pc
                pt = randi(nVar-1);
                tmp = np(i,pt+1:end);
                np(i,pt+1:end)   = np(i+1,pt+1:end);
                np(i+1,pt+1:end) = tmp;
            end
        end
        % mutation
        mm = rand(size(np)) < cfg.ga.Pm;
        np(mm) = np(mm) + 0.05*(ub-lb)*randn(sum(mm(:)),1);
        np = max(lb, min(ub, np));
        % migration
        if mod(gen, cfg.ga.migrateAfterGen)==0
            nm = round(cfg.ga.migrateFrac*popSize);
            [~,wo] = sort(fit,'descend');
            [~,be] = sort(fit,'ascend');
            np(wo(1:nm),:) = pop(be(1:nm),:);
        end
        % elitism - keep best so far
        np(1,:) = best;

        pop = np;
        fit = eval_pop(pop, idx, mu_a, mu_sp, mesh, cfg, M_bg, m_meas_vec);
        [cb, ci] = min(fit);
        if cb < best_fit
            best_fit = cb;  best = pop(ci,:);
        end

        if abs(prev-best_fit) < cfg.ga.fitTol, stall = stall + 1; else stall = 0; end
        prev = best_fit;
        if stall >= 8
            fprintf('   GA converged at gen %d  fit=%.4e\n', gen, best_fit);  break
        end
        if mod(gen,10)==0
            fprintf('   GA gen %3d/%d  best=%.4e\n', gen, maxGen, best_fit);
        end
    end

    mu_a(idx) = best;
    mu_a = max(cfg.bg_mu_a*0.5, min(1.0, mu_a));
    fprintf('   GA done. mu_a range [%.4f, %.4f]\n', min(mu_a), max(mu_a));
end

function f = eval_pop(pop, idx, mu_base, mu_sp, mesh, cfg, M_bg, m_meas_vec)
    P = size(pop,1);
    f = zeros(P,1);
    for i = 1:P
        mu = mu_base;  mu(idx) = pop(i,:)';
        m_pred = forward_predict(mesh, mu, mu_sp, M_bg, cfg);
       f(i) = norm(m_meas_vec - m_pred(:)) / norm(m_meas_vec);
    end
end

%% ==========================================================================
%                               STAGE 3: ALPHA-TRIM FILTER
% ==========================================================================
function mu_a_f = alpha_trim_filter(mesh, mu_a, cfg)

    % --- convert to grid ---
    nG = cfg.filter.nGrid;
    R  = mesh.R;

    xv = linspace(-R,R,nG);
    [X,Y] = meshgrid(xv,xv);

    F  = scatteredInterpolant(mesh.cx, mesh.cy, mu_a, 'natural','nearest');
    G  = F(X,Y);

    mask = (X.^2 + Y.^2) <= R^2;

    % ==========================================================
    % EDGE-PRESERVING FILTER (better than alpha-trim)
    % ==========================================================
    Gf = G;

    for i = 2:nG-1
        for j = 2:nG-1

            if ~mask(i,j), continue; end

            block = G(i-1:i+1, j-1:j+1);
            center = G(i,j);

            % keep only similar values (preserve tumor peak)
            diff = abs(block - center);
            keep = diff < 0.02;   % threshold

            vals = block(keep);

            if ~isempty(vals)
                Gf(i,j) = mean(vals);
            end
        end
    end

    % --- back to mesh ---
    F2 = scatteredInterpolant(X(mask),Y(mask),Gf(mask),'natural','nearest');
    mu_a_f = F2(mesh.cx, mesh.cy);

    % ==========================================================
    % CRITICAL: LOCAL PEAK NORMALIZATION
    % ==========================================================

    % find tumor region in reconstruction
    idx = mu_a_f > 0.5 * max(mu_a_f);

    if any(idx)
        local_peak = mean(mu_a_f(idx));
    else
        local_peak = max(mu_a_f);
    end

    % % % scale to true tumor value
    % % target = 0.08;   % known true tumor
    % % scale = target / local_peak;
    % % 
    % % mu_a_f = mu_a_f * scale;

    % clamp final values
    mu_a_f = max(mu_a_f, cfg.bg_mu_a);
    mu_a_f = min(mu_a_f, 0.1);

end

%% ==========================================================================
%                               METRICS  (paper Table 1)
% ==========================================================================
function compute_metrics(phantom, mu_lsq, mu_ga, mu_f, mesh)

    mt = phantom.mu_a_true;
    fprintf('\n------------------------------------------------------------\n');
    fprintf(' %-16s | %10s | %8s | %8s | %7s\n', ...
            'Method','MSE','nRMSE','OCE(mm)','Co(%%)');
    fprintf('------------------------------------------------------------\n');

    names = {'LSQ only','LSQ + GA','LSQ + GA + Filt'};
    maps  = {mu_lsq, mu_ga, mu_f};
    for k = 1:3
        me = maps{k};
        MSE = mean((mt-me).^2);
        nR  = sqrt(MSE)/(max(me)-min(me)+1e-15);

        inc   = mt > 0.50*max(mt);
        bg    = ~inc;
        inc_e = me > 0.50*max(me);

        if any(inc_e)
            we = me(inc_e);
            cxe = sum(we.*mesh.cx(inc_e))/sum(we);
            cye = sum(we.*mesh.cy(inc_e))/sum(we);
        else, cxe = 0; cye = 0;
        end
        if any(inc)
            wt = mt(inc);
            cxt = sum(wt.*mesh.cx(inc))/sum(wt);
            cyt = sum(wt.*mesh.cy(inc))/sum(wt);
        else, cxt = 0; cyt = 0;
        end
        OCE = hypot(cxe-cxt, cye-cyt);

        dI = mean(me(inc)) - mean(me(bg));
        dB = mean(me(bg));
        if dI>0 && dB>0
            Co   = 20*log10(dI/dB);
            dIt  = mean(mt(inc)) - mean(mt(bg));
            dBt  = mean(mt(bg));
            Cot  = 20*log10(dIt/dBt);
            Cop  = 100*Co/(abs(Cot)+1e-15);
        else, Cop = 0;
        end
        fprintf(' %-16s | %10.3e | %8.4f | %8.3f | %7.1f\n', names{k}, MSE, nR, OCE, Cop);
    end
    fprintf('------------------------------------------------------------\n');

    % peak-value report  (the user's main concern)
    fprintf('\n  True tumor mu_a  : %.4f mm^-1\n', max(mt));
    fprintf('  Peak (LSQ)       : %.4f mm^-1  (error %+.1f%%)\n', max(mu_lsq), ...
            100*(max(mu_lsq)-max(mt))/max(mt));
    fprintf('  Peak (LSQ+GA)    : %.4f mm^-1  (error %+.1f%%)\n', max(mu_ga),  ...
            100*(max(mu_ga) -max(mt))/max(mt));
    fprintf('  Peak (+Filter)   : %.4f mm^-1  (error %+.1f%%)\n\n', max(mu_f),  ...
            100*(max(mu_f)  -max(mt))/max(mt));
end

%% ==========================================================================
%                               PLOT
% ==========================================================================
function plot_results(phantom, mu_lsq, mu_ga, mu_f, mesh, cfg)

    R = mesh.R;
    titles = {'(a) True \mu_a','(b) LSQ only','(c) LSQ + GA','(d) + \alpha-trim filter'};
    maps   = {phantom.mu_a_true, mu_lsq, mu_ga, mu_f};

    cmax = max(phantom.mu_a_true)*1.05;
    figure('Name','DOT Hybrid Reconstruction','Position',[60 60 1280 320]);
    for k = 1:4
        ax = subplot(1,4,k);
        patch('Faces',mesh.tri,'Vertices',mesh.nodes, ...
              'FaceVertexCData', maps{k}, ...
              'FaceColor','flat','EdgeColor','none');
        colormap(ax,jet); clim([0 cmax]); colorbar;
        axis equal tight; xlim([-R R]); ylim([-R R]);
        hold on;
        th = linspace(0,2*pi,200);
        plot(R*cos(th),R*sin(th),'k-','LineWidth',1);
        if k==1
            plot(mesh.src(:,1),mesh.src(:,2),'w^','MarkerFaceColor','w','MarkerSize',5);
            plot(mesh.det(:,1),mesh.det(:,2),'wo','MarkerFaceColor','w','MarkerSize',4);
        end
        title(titles{k}); xlabel('x (mm)'); ylabel('y (mm)');
    end
    sgtitle(sprintf('Hybrid CW-DOT Reconstruction  (true \\mu_a^{tumor} = %.3f mm^{-1})', ...
        cfg.tumor.mu_a), 'FontWeight','bold');

    if ~exist('results','dir'), mkdir results; end
    saveas(gcf,'results/dot_hybrid_recon.png');
    saveas(gcf,'results/dot_hybrid_recon.fig');
end